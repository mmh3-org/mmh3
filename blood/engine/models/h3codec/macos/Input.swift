import AVFoundation
import ImageIO

private func readTrack(_ asset: AVAsset, _ output: AVAssetReaderOutput,
                       _ consume: (CMSampleBuffer) throws -> Bool) throws
{
    let reader = try AVAssetReader(asset: asset)
    guard reader.canAdd(output) else {
        throw Failure("Cannot read \(output.mediaType)")
    }
    reader.add(output)
    guard reader.startReading() else {
        throw reader.error ?? Failure("Cannot start media reader")
    }
    defer { if reader.status == .reading { reader.cancelReading() } }
    while let sample = output.copyNextSampleBuffer() {
        // AVAssetReader can mark an edit boundary with an empty timing sample.
        if sample.numSamples == 0, sample.dataBuffer == nil { continue }
        if try !autoreleasepool(invoking: { try consume(sample) }) { return }
    }
    guard reader.status == .completed else {
        throw reader.error ?? Failure("Incomplete media track")
    }
}

private func parameters(_ format: CMFormatDescription) throws -> ([UInt8], Int) {
    var count = 0
    var length: Int32 = 0
    var sets = [UInt8]()
    repeat {
        var ptr: UnsafePointer<UInt8>?
        var size = 0
        var total = 0
        try checked(CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, parameterSetIndex: count,
                                                                       parameterSetPointerOut: &ptr, parameterSetSizeOut: &size, parameterSetCountOut: &total,
                                                                       nalUnitHeaderLengthOut: &length), "Read H.264 parameters")
        guard let ptr, size > 0, size <= 65535, [1, 2, 4].contains(length) else {
            throw Failure("Invalid H.264 parameter set")
        }
        sets += [0, 0, UInt8(size >> 8), UInt8(size & 255)]
        sets += UnsafeBufferPointer(start: ptr, count: size)
        count += 1
        if count >= total { break }
    } while true
    return (sets, Int(length))
}

func accessUnit(_ bytes: [UInt8], _ length: Int) throws -> [UInt8] {
    var out = [UInt8]()
    var i = 0
    while i < bytes.count {
        guard length <= bytes.count - i else {
            throw Failure("Truncated H.264 length")
        }
        let size = bytes[i ..< i + length].reduce(0) { $0 * 256 + Int($1) }
        guard size > 0, size <= bytes.count - i - length else {
            throw Failure("Invalid H.264 unit")
        }
        if length != 4 {
            out += repeatElement(0, count: 4 - length)
            out += bytes[i ..< i + length + size]
        }
        i += length + size
    }
    return length == 4 ? bytes : out
}

extension Input {
    func image(_ url: URL) -> Bool {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else {
            return false
        }
        width = image.width
        height = image.height
        guard width > 0, height > 0, width <= 89478485 / height else {
            return false
        }
        let n = width * height
        var rgba = [UInt8](repeating: 0, count: n * 4)
        let ok = rgba.withUnsafeMutableBytes { data in
            guard let ctx = CGContext(data: data.baseAddress, width: width, height: height,
                                      bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else {
                return false
            }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard ok else {
            return false
        }
        frames = [(0 ..< 3 * n).map { Float(rgba[4 * ($0 % n) + $0 / n]) / 255 }]
        return true
    }

    func soundtrack(_ asset: AVAsset, required: Bool) throws {
        guard let track = asset.tracks(withMediaType: .audio).first else {
            if required { throw Failure("Missing audio track") }
            return
        }
        let output = AVAssetReaderAudioMixOutput(audioTracks: [track], audioSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 32000,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false, AVLinearPCMIsBigEndianKey: false
        ])
        var right = [Float]()
        let duration = CMTimeConvertScale(track.timeRange.duration, timescale: 32000, method: .roundTowardZero)
        guard duration.isNumeric, duration.value > 0, duration.value <= 16777216 else {
            throw Failure("Audio exceeds 128 MiB or has invalid duration")
        }
        try readTrack(asset, output) { buffer in
            if buffer.numSamples == 0 { return true }
            guard let data = buffer.dataBuffer, let format = buffer.formatDescription,
                  let desc = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee,
                  desc.mSampleRate == 32000, desc.mChannelsPerFrame > 0
            else {
                throw Failure("Expected interleaved 32 kHz audio")
            }
            let channels = Int(desc.mChannelsPerFrame)
            let count = min(buffer.numSamples, Int(duration.value) - self.audio.count)
            guard channels <= 64, count > 0, count * channels * 4 <= data.dataLength else {
                throw Failure("Invalid PCM block")
            }
            var pcm = [Float](repeating: 0, count: count * channels)
            try checked(CMBlockBufferCopyDataBytes(data, atOffset: 0, dataLength: count * channels * 4,
                                                   destination: &pcm), "Read PCM")
            for i in 0 ..< count {
                let l = pcm[i * channels]
                let r = pcm[i * channels + min(channels - 1, 1)]
                guard l.isFinite, r.isFinite else {
                    throw Failure("Non-finite PCM")
                }
                self.audio.append(min(1, max(-1, l)))
                right.append(min(1, max(-1, r)))
            }
            return self.audio.count < duration.value
        }
        guard !audio.isEmpty else {
            throw Failure("Empty soundtrack")
        }
        audio += right
    }

    func video(_ asset: AVAsset, _ limit: Int) throws {
        guard let track = asset.tracks(withMediaType: .video).first,
              let description = track.formatDescriptions.first
        else {
            throw Failure("Missing video track")
        }
        let format = description as! CMFormatDescription
        guard CMFormatDescriptionGetMediaSubType(format) == kCMVideoCodecType_H264 else {
            throw Failure("Expected H.264 video")
        }
        fps = Double(track.nominalFrameRate)
        guard fps.isFinite, fps > 0 else {
            throw Failure("Invalid frame rate")
        }
        let (sets, length) = try parameters(format)
        func failure() -> Failure {
            Failure(decoderError().map { String(cString: $0) } ?? "VideoToolbox decoder failed")
        }
        guard let decoder = decoderCreate(sets, sets.count) else {
            throw failure()
        }
        defer { decoderDestroy(decoder) }
        var w: Int32 = 0
        var h: Int32 = 0
        var matrix: Int32 = 0
        var full: Int32 = 0
        decoderSize(decoder, &w, &h, &matrix, &full)
        width = Int(w)
        height = Int(h)
        let n = width * height
        guard n > 0, n <= 16777216 else {
            throw Failure("Video frame exceeds 16 megapixels")
        }
        var times = [CMTime]()
        var pending = [(CMTime, [UInt8])]()
        func drain() throws {
            while decoderReady(decoder) > 0 {
                var bytes = [UInt8](repeating: 0, count: n * 3 / 2)
                var index = 0
                guard decoderTake(decoder, &bytes, n * 3 / 2, &index) == 0, times.indices.contains(index) else {
                    throw Failure("Invalid decoded frame")
                }
                pending.append((times[index], bytes))
            }
        }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        try readTrack(asset, output) { sample in
            guard sample.numSamples == 1, sample.presentationTimeStamp.isNumeric,
                  let desc = sample.formatDescription, CMFormatDescriptionEqual(desc, otherFormatDescription: format),
                  let block = sample.dataBuffer, block.dataLength > 0, block.dataLength <= 67108864
            else {
                throw Failure("Invalid, oversized or changing H.264 sample")
            }
            var bytes = [UInt8](repeating: 0, count: block.dataLength)
            try checked(CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: block.dataLength,
                                                   destination: &bytes), "Read H.264 sample")
            let unit = try accessUnit(bytes, length)
            times.append(sample.presentationTimeStamp)
            if decoderFeed(decoder, unit, unit.count, times.count - 1) != 0 { throw failure() }
            try drain()
            // H.264 can reorder up to 16 pictures before display.
            return times.count < min(limit, 89478485 / n) + 16
        }
        if decoderFlush(decoder) != 0 { throw failure() }
        try drain()
        let count = min(limit, pending.count)
        guard count >= (limit == 1 ? 1 : 5) else {
            throw Failure("Too few decoded frames")
        }
        let kept = limit == 1 ? 1 : count - (count - 5) % 17
        guard kept <= 89478485 / n else {
            throw Failure("Clip exceeds 256 MiB RGB24")
        }
        pending.sort { $0.0 < $1.0 }
        for (_, data) in pending.prefix(kept) { frames.append(rgb(data, width, height, matrix, full != 0)) }
    }
}
