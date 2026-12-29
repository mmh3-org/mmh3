import Foundation
import Metal

@_cdecl("mmh3_gpu_backend")
public func gpuBackend() -> UInt32 { 1 }

@_cdecl("mmh3_bench_mma_peak")
public func gpuMmaPeak(_: Int32, _: Int32, _: UnsafeMutablePointer<Float>,
                       _: UnsafeMutablePointer<CChar>, _: UInt) -> Int32 { -1 }

@_cdecl("mmh3_bench_memory_copy")
public func gpuMemoryCopy(_: UInt, _: Int32, _: UnsafeMutablePointer<Float>,
                          _: UnsafeMutablePointer<Float>, _: UnsafeMutablePointer<CChar>,
                          _: UInt) -> Int32 { -1 }

@_cdecl("mmh3_gpu_count")
public func gpuCount() -> UInt32 { MTLCreateSystemDefaultDevice() == nil ? 0 : 1 }

@_cdecl("mmh3_gpu_name")
public func gpuName(_ index: UInt32, _ name: UnsafeMutablePointer<CChar>, _ capacity: Int) -> Int32 {
    guard index == 0, let device = MTLCreateSystemDefaultDevice() else {
        return -1
    }
    let bytes = device.name.utf8CString
    guard bytes.count <= capacity else {
        return -1
    }
    bytes.withUnsafeBufferPointer { name.update(from: $0.baseAddress!, count: $0.count) }
    return Int32(bytes.count - 1)
}

@_cdecl("mmh3_gpu_create_on")
public func gpuCreate(_ index: UInt32, _ source: UnsafePointer<CChar>, _ tensorSource: UnsafePointer<CChar>)
    -> UnsafeMutableRawPointer?
{
    guard index == 0 else {
        return nil
    }
    return metalCreate(source, tensorSource)
}

@_cdecl("mmh3_gpu_destroy")
public func gpuDestroy(_ ctx: UnsafeMutableRawPointer) { metalDestroy(ctx) }

@_cdecl("mmh3_gpu_supports_tensor_ops")
public func gpuFast(_ ctx: UnsafeMutableRawPointer) -> Bool { metalSupportsTensorOps(ctx) }

@_cdecl("mmh3_gpu_int8_fp8")
public func gpuInt8Fp8(_: UnsafeMutableRawPointer) -> Int32 { 0 }

@_cdecl("mmh3_gpu_submit")
public func gpuSubmit(_ ctx: UnsafeMutableRawPointer) -> Int32 { metalSubmit(ctx) }

@_cdecl("mmh3_gpu_synchronize")
public func gpuSync(_ ctx: UnsafeMutableRawPointer) -> Int32 { metalSynchronize(ctx) }

@_cdecl("mmh3_gpu_memory_info_on")
public func gpuMemory(_ index: UInt32, _ data: UnsafeMutablePointer<UInt64>) -> Int32 { index == 0 ? metalMemoryInfo(data) : -1 }

@_cdecl("mmh3_gpu_pool_limits")
public func gpuPoolLimits(_ ctx: UnsafeMutableRawPointer, _ counts: UnsafeMutablePointer<UInt64>) {
    metalPoolLimits(ctx, counts)
}

@_cdecl("mmh3_gpu_stats")
public func gpuStats(_ ctx: UnsafeMutableRawPointer, _ counts: UnsafeMutablePointer<UInt64>) {
    metalStats(ctx, counts)
}

@_cdecl("mmh3_gpu_scratch")
public func gpuScratch(
    _ ctx: UnsafeMutableRawPointer, _ count: Int, _ flexible: Bool, _ limit: UInt64
) -> UnsafeMutableRawPointer? {
    guard flexible else {
        return metalScratch(ctx, count, nil, limit)
    }
    var capacity = count
    return metalScratch(ctx, count, &capacity, limit)
}

@_cdecl("mmh3_gpu_alloc")
public func gpuAlloc(
    _ ctx: UnsafeMutableRawPointer, _ count: Int, _ data: UnsafeRawPointer?, _ limit: UInt64
)
    -> UnsafeMutableRawPointer?
{
    metalAlloc(ctx, count, data, limit)
}

// A new shared buffer is exclusively writable until its first dispatch.
@_cdecl("mmh3_gpu_storage")
public func gpuStorage(_ pointer: UnsafeMutableRawPointer, _ length: Int) -> UnsafeMutableRawPointer? {
    metalStorage(pointer, length, false)
}

// Only resident weights bypass reuse. Streamed tensors can reuse the same storage
// once their command buffer has completed.
@_cdecl("mmh3_gpu_mark_weight")
public func gpuMarkWeight(_ pointer: UnsafeMutableRawPointer) {
    autoreleasepool {
        let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
        if let buffer = object as? MTLBuffer {
            buffer.label = "weights"
        }
    }
}

@_cdecl("mmh3_gpu_free")
public func gpuFree(_ ctx: UnsafeMutableRawPointer, _ buf: UnsafeMutableRawPointer) { metalFree(ctx, buf) }

@_cdecl("mmh3_gpu_write")
public func gpuWrite(_ buffer: UnsafeMutableRawPointer, _ data: UnsafeRawPointer, _ count: Int) -> Int32 {
    guard let dest = gpuStorage(buffer, count) else {
        return -1
    }
    dest.copyMemory(from: data, byteCount: count)
    return 0
}

@_cdecl("mmh3_gpu_read")
public func gpuRead(_ buf: UnsafeMutableRawPointer, _ dest: UnsafeMutableRawPointer, _ count: Int) -> Int32 {
    metalRead(buf, dest, count)
    return 0
}

@_cdecl("mmh3_gpu_dispatch")
public func gpuDispatch(
    _ ctx: UnsafeMutableRawPointer, _ name: UnsafePointer<CChar>,
    _ buffers: UnsafePointer<UnsafeMutableRawPointer>, _ count: Int,
    _ parameters: UnsafeRawPointer, _ bytes: Int, _ threads: Int, _ groupSize: Int, _ groups: Bool
) -> Int32 {
    metalDispatch(ctx, name, buffers, count, parameters, bytes, threads, groupSize, groups)
}

// Opt-in: cached checkpoint pages occupy unified memory next to their copy on the GPU.
@_cdecl("mmh3_gpu_set_nocache")
public func gpuSetNoCache(_ fd: Int32) {
    guard let raw = getenv("MMH3_NOCACHE") else {
        return
    }
    let value = String(cString: raw)
    guard !value.isEmpty, value != "0" else {
        return
    }
    _ = fcntl(fd, F_NOCACHE, 1)
}

@_cdecl("mmh3_gpu_matmul")
public func gpuProduct(
    _ ctx: UnsafeMutableRawPointer, _ a: UnsafeMutableRawPointer, _ b: UnsafeMutableRawPointer,
    _ c: UnsafeMutableRawPointer, _ m: Int, _ n: Int, _ k: Int, _ stride: Int, _ offset: Int, _ halfInputs: Bool
) -> Int32 {
    metalMatmul(ctx, a, b, c, m, n, k, stride, offset, halfInputs)
}
