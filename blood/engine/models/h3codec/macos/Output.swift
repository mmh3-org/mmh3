import AVFoundation
import Metal

private func sample<T>(_ bytes: [T], _ format: CMFormatDescription, _ start: Int,
                       _ scale: Int32, _ count: Int = 1) throws -> CMSampleBuffer
{
    let size = bytes.count * MemoryLayout<T>.stride
    var block: CMBlockBuffer?
    try checked(CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil,
                                                   blockLength: size, blockAllocator: nil, customBlockSource: nil, offsetToData: 0,
                                                   dataLength: size, flags: 0, blockBufferOut: &block), "Allocate media block")
    guard let block else {
        throw Failure("Missing media block")
    }
    try bytes.withUnsafeBytes {
        try checked(CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block,
                                                  offsetIntoDestination: 0, dataLength: size), "Copy sample")
    }
    let pts = CMTime(value: Int64(start), timescale: scale)
    var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: scale),
                                    presentationTimeStamp: pts, decodeTimeStamp: .invalid)
    var buffer: CMSampleBuffer?
    var unit = size / count
    try checked(CMSampleBufferCreateReady(allocator: nil, dataBuffer: block, formatDescription: format,
                                          sampleCount: count, sampleTimingEntryCount: 1, sampleTimingArray: &timing,
                                          sampleSizeEntryCount: 1, sampleSizeArray: &unit, sampleBufferOut: &buffer), "Create sample")
    guard let buffer else {
        throw Failure("Missing sample")
    }
    return buffer
}

private func h264(_ sps: [UInt8], _ pps: [UInt8]) throws -> CMFormatDescription {
    var format: CMFormatDescription?
    try sps.withUnsafeBufferPointer { s in
        try pps.withUnsafeBufferPointer { p in
            try checked(CMVideoFormatDescriptionCreateFromH264ParameterSets(allocator: nil,
                                                                            parameterSetCount: 2, parameterSetPointers: [s.baseAddress!, p.baseAddress!],
                                                                            parameterSetSizes: [s.count, p.count], nalUnitHeaderLength: 4,
                                                                            formatDescriptionOut: &format), "Create H.264 format")
        }
    }
    guard let format else {
        throw Failure("Missing H.264 format")
    }
    return format
}

enum Frames {
    case planes(UnsafePointer<Float>)
    case yuv420(UnsafePointer<UInt8>)
    case metal(UnsafeMutableRawPointer)
}

func encode(_ url: URL, _ pixels: Frames, _ sound: UnsafePointer<Float>,
            _ w: Int, _ h: Int, _ t: Int, _ samples: Int) throws
{
    func failure() -> Failure {
        Failure(encoderError().map { String(cString: $0) } ?? "VideoToolbox encoder failed")
    }
    guard let encoder = encoderCreate(Int32(w), Int32(h), 24) else {
        throw failure()
    }
    defer { encoderDestroy(encoder) }
    func packet(_ kind: Int32) throws -> [UInt8] {
        var size = 0
        let ptr = encoderBytes(encoder, kind, &size)
        guard size > 0 else {
            throw Failure("Empty H.264 packet or parameter set")
        }
        return Array(UnsafeRawBufferPointer(start: ptr, count: size))
    }
    if case .metal(let pointer) = pixels {
        guard let buffer = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as? MTLBuffer,
              buffer.length == 3 * w * h * t * MemoryLayout<Float>.stride
        else {
            throw Failure("Unexpected Metal frame buffer")
        }
        guard encoderEnableMetal(encoder, nv12Source) == 0 else {
            throw failure()
        }
    }
    func submit(_ i: Int) throws {
        let status: Int32 = switch pixels {
        case .planes(let host): encoderEncode(encoder, yuv(host, w, h, t, i), Int64(i))
        case .yuv420(let frames):
            encoderEncode(encoder, frames.advanced(by: i * w * h * 3 / 2), Int64(i))
        case .metal(let buffer): encoderEncodeMetal(encoder, buffer, t, Int64(i), Int64(i))
        }
        if status != 0 { throw failure() }
    }
    try submit(0)
    let sps = try packet(1)
    let pps = try packet(2)
    let format = try h264(sps, pps)
    let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
    defer { if writer.status == .writing { writer.cancelWriting() } }
    let video = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: format)
    let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: [
        AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 32000,
        AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 192000
    ])
    for input in [video, audio] {
        guard writer.canAdd(input) else {
            throw Failure("Cannot add \(input.mediaType) to MP4")
        }
        writer.add(input)
    }
    guard writer.startWriting() else {
        throw writer.error ?? Failure("Cannot start MP4 writer")
    }
    writer.startSession(atSourceTime: .zero)
    let interleaved = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 32000,
                                    channels: 2, interleaved: true)!
    var frame = 0
    var offset = 0
    let length = t * 32000 / 24
    var last = DispatchTime.now()
    while frame < t || offset < length {
        guard writer.status == .writing else {
            throw writer.error ?? Failure("MP4 writer stopped")
        }
        if frame < t, video.isReadyForMoreMediaData {
            try autoreleasepool {
                if frame > 0 {
                    try submit(frame)
                    guard try packet(1) == sps, try packet(2) == pps else {
                        throw Failure("H.264 configuration changed")
                    }
                }
                let buffer = try sample(packet(0), format, frame, 24)
                if !encoderKeyframe(encoder) {
                    let entries = CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: true)!
                    let entry = unsafeBitCast(CFArrayGetValueAtIndex(entries, 0), to: CFMutableDictionary.self)
                    CFDictionarySetValue(entry, Unmanaged.passUnretained(kCMSampleAttachmentKey_NotSync).toOpaque(),
                                         Unmanaged.passUnretained(kCFBooleanTrue).toOpaque())
                }
                guard video.append(buffer) else {
                    throw writer.error ?? Failure("Cannot append video")
                }
            }
            frame += 1
            if frame == t { video.markAsFinished() }
        } else if offset < length, audio.isReadyForMoreMediaData {
            let count = min(4096, length - offset)
            try autoreleasepool {
                let buffer = try sample(pcm(sound, samples, offset, count), interleaved.formatDescription, offset, 32000, count)
                guard audio.append(buffer) else {
                    throw writer.error ?? Failure("Cannot append audio")
                }
            }
            offset += count
            if offset == length { audio.markAsFinished() }
        } else {
            if DispatchTime.now().uptimeNanoseconds - last.uptimeNanoseconds > 30_000_000_000 {
                throw Failure("Timed out waiting for MP4 writer")
            }
            Thread.sleep(forTimeInterval: 0.001)
            continue
        }
        last = .now()
    }
    writer.endSession(atSourceTime: CMTime(value: Int64(t), timescale: 24))
    let done = DispatchSemaphore(value: 0)
    writer.finishWriting { done.signal() }
    guard done.wait(timeout: .now() + 30) == .success, writer.status == .completed else {
        throw writer.error ?? Failure("MP4 finalisation failed or timed out")
    }
}
