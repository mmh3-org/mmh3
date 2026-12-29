import Foundation

func yuv(_ p: UnsafePointer<Float>, _ w: Int, _ h: Int, _ t: Int, _ f: Int) -> [UInt8] {
    let n = w * h
    let stride = n * t
    var data = [UInt8](repeating: 0, count: n * 3 / 2)
    let red: Float = 0.2126
    let blue: Float = 0.0722
    func luma(_ r: Float, _ g: Float, _ b: Float) -> Float {
        red * r + (1 - red - blue) * g + blue * b
    }
    func mean(_ i: Int) -> Float { (p[i] + p[i + 1] + p[i + w] + p[i + w + 1]) / 4 }
    func byte(_ x: Float) -> UInt8 { UInt8(min(255, max(0, x.rounded()))) }
    for k in 0 ..< n {
        let i = f * n + k
        data[k] = byte(16 + 219 * luma(p[i], p[i + stride], p[i + 2 * stride]))
    }
    for k in 0 ..< n / 4 {
        let i = f * n + k / (w / 2) * 2 * w + k % (w / 2) * 2
        let r = mean(i)
        let g = mean(i + stride)
        let b = mean(i + 2 * stride)
        let y = luma(r, g, b)
        data[n + k] = byte(128 + 224 * ((b - y) / (2 * (1 - blue))))
        data[n + n / 4 + k] = byte(128 + 224 * ((r - y) / (2 * (1 - red))))
    }
    return data
}

func rgb(_ data: [UInt8], _ w: Int, _ h: Int, _ matrix: Int32, _ full: Bool) -> [Float] {
    let r: Float
    let b: Float
    switch matrix {
    case 1: (r, b) = (0.2126, 0.0722)
    case 5, 6: (r, b) = (0.299, 0.114)
    case 7: (r, b) = (0.212, 0.087)
    case 9, 10: (r, b) = (0.2627, 0.0593)
    default: (r, b) = h > 576 ? (0.2126, 0.0722) : (0.299, 0.114)
    }
    let g = 1 - r - b
    let cr = 2 * (1 - r)
    let cb = 2 * (1 - b)
    let n = w * h
    func code(_ x: Float) -> Float { (min(1, max(0, x)) * 255).rounded() / 255 }
    var out = [Float](repeating: 0, count: n * 3)
    for i in 0 ..< n {
        let k = n + (i / w / 2) * w + (i % w / 2) * 2
        let y = (Float(data[i]) - (full ? 0 : 16)) / (full ? 255 : 219)
        let u = (Float(data[k]) - 128) / (full ? 255 : 224)
        let v = (Float(data[k + 1]) - 128) / (full ? 255 : 224)
        out[i] = code(y + cr * v)
        out[n + i] = code(y - cb * b / g * u - cr * r / g * v)
        out[2 * n + i] = code(y + cb * u)
    }
    return out
}

func pcm(_ sound: UnsafePointer<Float>, _ samples: Int, _ start: Int, _ count: Int) -> [Float] {
    var out = [Float](repeating: 0, count: count * 2)
    for i in 0 ..< count where start + i < samples {
        for c in 0 ..< 2 { out[2 * i + c] = min(1, max(-1, sound[c * samples + start + i])) }
    }
    return out
}
