import Foundation

@main
struct Tests {
    static func main() throws {
        let planes: [Float] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
        precondition(yuv(planes, 2, 2, 2, 0) == [235, 235, 235, 235, 128, 128])
        let red = yuv(planes, 2, 2, 2, 1)
        precondition(red == [63, 63, 63, 63, 102, 240])
        let decoded = rgb(red, 2, 2, 1, false)
        precondition(decoded[0] > 0.99 && decoded[4] < 0.01 && decoded[8] < 0.01)
        precondition(rgb([0, 255, 0, 255, 128, 128], 2, 2, 6, true) == [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        let audio: [Float] = [-2, 0.25, 2, -0.5]
        precondition(pcm(audio, 2, 0, 1) == [-1, 1])
        precondition(pcm(audio, 2, 1, 3) == [0.25, -0.5, 0, 0, 0, 0])
        var message = [UInt8](repeating: 0, count: 1024)
        precondition(writeYUV("unused", red, audio, 2, 3, 1, 2, &message) != 0)
        precondition(writeYUV("unused", red, audio, 2, 2, Int.max, 2, &message) != 0)
        let unit = try accessUnit([0, 1, 65, 0, 2, 66, 67], 2)
        precondition(unit == [0, 0, 0, 1, 65, 0, 0, 0, 2, 66, 67])
        precondition((try? accessUnit([0, 0, 0, 2, 1], 4)) == nil)
        let input = Input()
        input.frames = [decoded]
        input.audio = audio
        let handle = Unmanaged.passRetained(input).toOpaque()
        defer { closeMedia(handle) }
        var dest = [Float](repeating: 0, count: 4)
        precondition(copyMedia(handle, 0, &dest, 4) != 0)
        precondition(copyMedia(handle, 1, &dest, 4) == 0 && dest == audio)
        if CommandLine.arguments.contains("--hardware") {
            for samples in [4000, 80123] {
                let path = FileManager.default.temporaryDirectory.appendingPathComponent("vt \(UUID()).mp4")
                defer { try? FileManager.default.removeItem(at: path) }
                let n = 322 * 242 * 6
                let pixels = [Float](repeating: 1, count: n) + [Float](repeating: 0, count: 2 * n)
                let sound = (0 ..< 2 * samples).map { Float(sin(Double($0) * 0.1)) * 0.25 }
                var error = [UInt8](repeating: 0, count: 1024)
                guard writeMedia(path.path, pixels, sound, 322, 242, 6, samples, &error) == 0 else {
                    throw Failure(String(decoding: error.prefix { $0 != 0 }, as: UTF8.self))
                }
                var info = [Int](repeating: 0, count: 4)
                var rate = 0.0
                guard let result = readMedia(path.path, 2, 22, &info, &rate, &error) else {
                    throw Failure(String(decoding: error.prefix { $0 != 0 }, as: UTF8.self))
                }
                defer { closeMedia(result) }
                print(info, rate)
                precondition(info == [322, 242, 5, 16000] && rate == 24)
                var frame = [Float](repeating: 0, count: n / 2)
                precondition(copyMedia(result, 0, &frame, n / 2) == 0 && frame[0] > 0.9 && frame[322 * 242] < 0.1)
            }
        }
    }
}
