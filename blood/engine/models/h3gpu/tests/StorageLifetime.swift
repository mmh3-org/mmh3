import Foundation
import Metal

@main
private enum StorageLifetime {
    static func main() {
        // A long-lived worker can keep the outer pool until the process exits.
        autoreleasepool {
            precondition(gpuCount() == 1)
            precondition(gpuCreate(1, "", "") == nil)
            var name = [CChar](repeating: 0, count: 256)
            precondition(gpuName(0, &name, 256) > 0)
            precondition(gpuName(1, &name, 256) == -1)
            var counts = [UInt64](repeating: 0, count: 2)
            precondition(gpuMemory(1, &counts) == -1)
            let device = gpuCreate(0, "#include <metal_stdlib>\nkernel void noop() {}", "")!
            var caps = [UInt64](repeating: 0, count: 2)
            gpuPoolLimits(device, &caps)
            precondition(caps[0] > 0 && caps[1] > 0)
            let bytes = 4096
            let handle = gpuAlloc(device, bytes, nil, 0)!
            weak var buffer: AnyObject?
            autoreleasepool {
                buffer = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
            }
            precondition(buffer != nil)
            precondition(gpuStorage(handle, bytes - 1) == nil)
            let storage = gpuStorage(handle, bytes)!
            storage.storeBytes(of: UInt32(137), as: UInt32.self)
            var result: UInt32 = 0
            precondition(gpuRead(handle, &result, MemoryLayout<UInt32>.stride) == 0)
            precondition(result == 137)
            gpuMarkWeight(handle)
            gpuFree(device, handle)
            // Evicting resident weights must give their memory back to Metal.
            precondition(buffer == nil, "Weight allocation lingered in activation pool")
            let budget: UInt64 = 32 << 20
            let idle = gpuScratch(device, 32 << 20, false, budget)!
            autoreleasepool {
                buffer = Unmanaged<AnyObject>.fromOpaque(idle).takeUnretainedValue()
            }
            gpuFree(device, idle)
            precondition(buffer != nil)
            let smaller = gpuAlloc(device, 24 << 20, nil, budget)!
            precondition(buffer == nil, "Idle scratch crowded out a host buffer")
            autoreleasepool {
                buffer = Unmanaged<AnyObject>.fromOpaque(smaller).takeUnretainedValue()
            }
            gpuFree(device, smaller)
            precondition(buffer != nil)
            let pageBytes = 16 << 20
            let pages = UnsafeMutableRawPointer.allocate(byteCount: pageBytes, alignment: 16 << 10)
            let weight = metalWrap(device, pages, pageBytes, { $0!.deallocate() }, pages, budget)!
            precondition(buffer == nil, "Idle scratch crowded out a mapped weight")
            precondition(gpuStorage(weight, pageBytes) == pages)
            gpuFree(device, weight)
            let last = gpuScratch(device, pageBytes, false, budget)!
            autoreleasepool {
                buffer = Unmanaged<AnyObject>.fromOpaque(last).takeUnretainedValue()
            }
            gpuFree(device, last)
            precondition(buffer != nil)
            gpuDestroy(device)
            if buffer != nil {
                print("The Metal allocation outlived its device and its last owner")
                exit(1)
            }
        }
    }
}
