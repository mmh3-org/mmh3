import AVFoundation

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ text: String) { description = text }
}

func checked(_ status: OSStatus, _ operation: String) throws {
    if status != noErr { throw Failure("\(operation) failed (OSStatus \(status))") }
}

func report(_ error: Error, _ buffer: UnsafeMutablePointer<UInt8>) {
    var message = String(describing: error)
    while message.utf8.count >= 1024 { message.removeLast() }
    for (i, b) in message.utf8.enumerated() { buffer[i] = b }
    buffer[message.utf8.count] = 0
}

final class Input {
    var width = 0
    var height = 0
    var fps = 0.0
    var frames = [[Float]]()
    var audio = [Float]()
}

@_cdecl("h3codec_apple")
public func hasAppleMedia() -> Int32 { 1 }

@_cdecl("h3codec_read")
public func readMedia(_ path: UnsafePointer<CChar>, _ mode: UInt64, _ limit: Int,
                      _ info: UnsafeMutablePointer<Int>, _ rate: UnsafeMutablePointer<Double>,
                      _ errorBuffer: UnsafeMutablePointer<UInt8>) -> UnsafeMutableRawPointer?
{
    autoreleasepool {
        do {
            let url = URL(fileURLWithPath: String(cString: path))
            guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw Failure("Expected a regular file")
            }
            let result = Input()
            let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            if mode != 1, mode != 0 || !result.image(url) {
                try result.video(asset, limit)
            }
            if mode != 0 { try result.soundtrack(asset, required: mode == 1) }
            info[0] = result.width
            info[1] = result.height
            info[2] = result.frames.count
            info[3] = result.audio.count
            rate.pointee = result.fps
            return Unmanaged.passRetained(result).toOpaque()
        } catch { report(error, errorBuffer)
            return nil
        }
    }
}

@_cdecl("h3codec_copy")
public func copyMedia(_ handle: UnsafeMutableRawPointer, _ index: Int,
                      _ dest: UnsafeMutablePointer<Float>, _ count: Int) -> Int32
{
    let input = Unmanaged<Input>.fromOpaque(handle).takeUnretainedValue()
    guard index >= 0, index <= input.frames.count else {
        return -1
    }
    let data = index == input.frames.count ? input.audio : input.frames[index]
    guard data.count == count, count > 0 else {
        return -1
    }
    data.withUnsafeBufferPointer { dest.update(from: $0.baseAddress!, count: count) }
    return 0
}

@_cdecl("h3codec_close")
public func closeMedia(_ handle: UnsafeMutableRawPointer) {
    Unmanaged<Input>.fromOpaque(handle).release()
}

@_cdecl("h3codec_write")
public func writeMedia(_ path: UnsafePointer<CChar>, _ pixels: UnsafePointer<Float>,
                       _ sound: UnsafePointer<Float>, _ w: Int, _ h: Int, _ t: Int,
                       _ samples: Int, _ errorBuffer: UnsafeMutablePointer<UInt8>) -> Int32
{
    writeFrames(path, .planes(pixels), sound, w, h, t, samples, errorBuffer)
}

@_cdecl("h3codec_write_yuv")
public func writeYUV(_ path: UnsafePointer<CChar>, _ frames: UnsafePointer<UInt8>,
                     _ sound: UnsafePointer<Float>, _ w: Int, _ h: Int, _ t: Int,
                     _ samples: Int, _ errorBuffer: UnsafeMutablePointer<UInt8>) -> Int32
{
    writeFrames(path, .yuv420(frames), sound, w, h, t, samples, errorBuffer)
}

@_cdecl("h3codec_write_device")
public func writeDevice(_ path: UnsafePointer<CChar>, _ buffer: UnsafeMutableRawPointer,
                        _ sound: UnsafePointer<Float>, _ w: Int, _ h: Int, _ t: Int,
                        _ samples: Int, _ errorBuffer: UnsafeMutablePointer<UInt8>) -> Int32
{
    writeFrames(path, .metal(buffer), sound, w, h, t, samples, errorBuffer)
}

private func writeFrames(_ path: UnsafePointer<CChar>, _ pixels: Frames,
                         _ sound: UnsafePointer<Float>, _ w: Int, _ h: Int, _ t: Int,
                         _ samples: Int, _ errorBuffer: UnsafeMutablePointer<UInt8>) -> Int32
{
    autoreleasepool {
        do {
            let url = URL(fileURLWithPath: String(cString: path))
            guard (1 ... 16384).contains(w), (1 ... 16384).contains(h), w % 2 == 0, h % 2 == 0,
                  (1 ... 12582).contains(t), samples > 0, samples <= Int.max / 8
            else {
                throw Failure("Invalid video input")
            }
            if FileManager.default.fileExists(atPath: url.path),
               try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile != true
            {
                throw Failure("Expected a regular output file")
            }
            let temp = url.deletingLastPathComponent().appendingPathComponent(".\(UUID()).mp4")
            defer { try? FileManager.default.removeItem(at: temp) }
            try encode(temp, pixels, sound, w, h, t, samples)
            guard rename(temp.path, url.path) == 0 else {
                throw Failure(String(cString: strerror(errno)))
            }
            return 0
        } catch { report(error, errorBuffer)
            return -1
        }
    }
}
