import Foundation
import Metal
import MetalPerformanceShaders

// Bytes every context holds in its pool, which the memory a caller is told it may still fill
// counts as free: a pooled buffer is handed out again, or let go of when the device needs the room.
private let poolLock = NSLock()
private let weightsLabel = "weights"
private var pooledEverywhere = 0

private func pooled(_ change: Int) {
    poolLock.lock()
    pooledEverywhere += change
    poolLock.unlock()
}

private typealias GridSplit = (parts: Int, logicalWidth: Int)

// A short projection has few row tiles. On M5 Max, four SIMD groups on a square tile
// keep more matrix units busy. With large weights, reloading them for each row tile
// costs more than this saves.
private func smallProductTile(_ key: String, _ p: UnsafePointer<UInt32>, _ groups: Int) -> Int? {
    // Only the output scales and optional bias are allowed in the finish.
    guard p[3] == 1 || p[3] == 3, p[4] == 0, p[5] == 4 else {
        return nil
    }
    let rows = Int(p[0])
    let outputs = Int(p[1])
    let depth = Int(p[2])
    guard (1 ... 128).contains(rows), (4096 ... 10240).contains(outputs), depth >= 4096,
          outputs % 64 == 0, depth % 256 == 0, outputs * depth <= 128 << 20
    else {
        return nil
    }
    if rows < 64 {
        guard key == "mpp_int8_short", groups == (outputs + 255) / 256, outputs <= 2 * depth else {
            return nil
        }
        return rows <= 32 || outputs <= 5120 ? 32 : 64
    }
    guard key == "mpp_int8_inside", groups == (outputs + 127) / 128,
          outputs <= 5120, outputs < depth
    else {
        return nil
    }
    return 64
}

// One context serves every thread of the process, one thread at a time: its lock is taken for the
// whole of every call that touches it, since its queue, its pipelines and its batch are one of
// each. Command buffers retain their inputs until completion. Host reads and foreign-queue exports
// synchronize; batches are bounded by work and allocation. A full batch is committed without
// waiting for it, so the GPU runs it while the next one is encoded, and at most `inFlightLimit`
// run at once.
private final class Context {
    let lock = NSLock()
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    var triedPictureQKV = false
    let tensorSource: String
    private var tensorLibrary: MTLLibrary?
    private var smallProducts: [Int: MTLComputePipelineState?] = [:]
    private lazy var fragments = probeFragments()
    var fragmentLayout: FragmentLayout { fragments.layout }
    var pipelines: [String: (state: MTLComputePipelineState, split: GridSplit?, groupWidth: Int?)] = [:]
    var optionalPipelines: [String: MTLComputePipelineState?] = [:]
    var pending: MTLCommandBuffer?
    var activeEncoder: MTLComputeCommandEncoder?
    var activePipeline: MTLComputePipelineState?
    var operations = 0
    var startingBatch = true
    var allocatedSinceSync = 0
    var products: [String: MPSMatrixMultiplication] = [:]
    private struct Released {
        let buffer: MTLBuffer
        let bytes: Int
        let readyAfter: UInt64
    }

    private var pool: [Released] = []
    private var lastSync: UInt64 = 0
    var inFlight: [MTLCommandBuffer] = []
    let inFlightLimit = 3
    var pooledBytes = 0 {
        didSet { pooled(pooledBytes - oldValue) }
    }

    // The pool holds buffers up to a quarter of what the device recommends one process fill, up to
    // 8 GB. A DiT block allocates the same few outputs of hundreds of megabytes each, and a fresh
    // one costs its pages on first touch, so the pool gains most when it holds them across steps.
    static let poolEntries = 256
    let poolLimit: Int
    let syncBudget: Int
    var submissions: UInt64 = 0
    var allocations: UInt64 = 0
    var reuses: UInt64 = 0
    var peakBytes: UInt64 = 0
    var executionError: Error?
    let name: UnsafeMutablePointer<CChar>

    init(source: String, tensorSource: String) throws {
        self.tensorSource = tensorSource
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw BridgeError.message("No Metal GPU is available")
        }

        self.device = device
        self.queue = queue
        poolLimit = min(Int(device.recommendedMaxWorkingSetSize) / 4, 8 << 30)
        syncBudget = min(max(256 << 20, poolLimit / 8), 512 << 20)
        let options = MTLCompileOptions()
        options.mathMode = .safe
        library = try device.makeLibrary(source: source, options: options)
        name = strdup(device.name)!
    }

    func optionalPipeline(_ name: String) -> MTLComputePipelineState? {
        if let cached = optionalPipelines[name] {
            return cached
        }
        guard let function = library.makeFunction(name: name) else {
            optionalPipelines[name] = .some(nil)
            return nil
        }
        do {
            let state = try device.makeComputePipelineState(function: function)
            optionalPipelines[name] = state
            return state
        } catch {
            optionalPipelines[name] = .some(nil)
            return nil
        }
    }

    private func disableInt8Depth32() {
        fragments.int8Depth32 = false
        tensorLibrary = nil
        smallProducts.removeAll()
    }

    @available(macOS 26.0, *)
    private func smallProductPipeline(_ tile: Int) -> MTLComputePipelineState? {
        if let cached = smallProducts[tile] {
            return cached
        }
        guard let source = try? tensorKernels() else {
            disableInt8Depth32()
            return nil
        }
        let name = tile == 32 ? "mpp_int8_32x32" : "mpp_int8_64x64"
        let state = optionalSIMDPipeline(name, in: source, width: 128)
        smallProducts[tile] = .some(state)
        return state
    }

    func specializedDispatch(
        key: String, buffers: Int, parameters: UnsafeRawPointer, bytes: Int,
        threads: Int, groupSize: Int, groups: Bool
    ) -> (pipeline: MTLComputePipelineState, gridThreads: Int, groupWidth: Int)? {
        guard groups, groupSize == 256 else {
            return nil
        }
        let words = parameters.assumingMemoryBound(to: UInt32.self)
        switch key {
        case "mpp_int8_short", "mpp_int8_inside":
            // The square products are tuned for devices that pass the depth-32 probe.
            guard #available(macOS 26.0, *), fragments.int8Depth32, buffers == 8,
                  bytes == 6 * MemoryLayout<UInt32>.stride,
                  let tile = smallProductTile(key, words, threads),
                  let state = smallProductPipeline(tile)
            else {
                return nil
            }
            let rows = Int(words[0])
            let outputs = Int(words[1])
            return (state, ((rows + tile - 1) / tile) * (outputs / tile), 128)
        case "attention_inputs":
            guard bytes >= 8 * MemoryLayout<UInt32>.stride else {
                return nil
            }
            let heads = words[0]
            let pairs = words[1]
            let dim = words[4]
            let int8 = words[6]
            guard dim == 64, pairs == 16, int8 == 0, heads > 0, heads <= UInt32.max / 64 else {
                return nil
            }
            let headChunks = (3 * Int(heads) + 7) / 8
            guard threads >= 0, threads <= Int(UInt32.max) / headChunks,
                  let state = optionalPipeline("attention_inputs_64_16_tiled"),
                  state.threadExecutionWidth == 32,
                  state.maxTotalThreadsPerThreadgroup >= 256
            else {
                return nil
            }
            return (state, threads * headChunks, 256)
        case "video_encoder_norm_partials":
            guard bytes >= 3 * MemoryLayout<UInt32>.stride else {
                return nil
            }
            let channels = Int(words[1])
            let target: (name: String, width: Int)? = if channels > 0, channels <= 256, channels % 32 == 0, 256 % channels == 0 {
                ("video_encoder_norm_partials_fast", 256)
            } else if channels == 512 {
                ("video_encoder_norm_partials_512", 512)
            } else if channels == 1024 {
                ("video_encoder_norm_partials_1024", 1024)
            } else {
                nil
            }
            guard let target,
                  let state = optionalPipeline(target.name),
                  state.maxTotalThreadsPerThreadgroup >= target.width
            else {
                return nil
            }
            return (state, threads, target.width)
        case "rotate_pack_linear_input":
            guard bytes == 3 * MemoryLayout<UInt32>.stride,
                  words[0] > 2048, words[0] <= 16384, words[1] == 1, words[2] == 0
            else {
                return nil
            }
            let wide = words[0] > 8192
            let width = wide ? 1024 : 512
            let name = wide ? "rotate_pack_linear_input_int8_wide" : "rotate_pack_linear_input_int8"
            guard let state = optionalPipeline(name),
                  state.threadExecutionWidth == 32,
                  state.maxTotalThreadsPerThreadgroup >= width
            else {
                return nil
            }
            return (state, threads, width)
        case "pack_linear_input":
            guard bytes >= 3 * MemoryLayout<UInt32>.stride else {
                return nil
            }
            let cols = Int(words[0])
            guard cols > 2048, cols <= 4096,
                  let state = optionalPipeline("pack_linear_input_wide"),
                  state.threadExecutionWidth == 32,
                  state.maxTotalThreadsPerThreadgroup >= 512
            else {
                return nil
            }
            return (state, threads, 512)
        default:
            return nil
        }
    }

    /// Where this GPU's cooperative tensors put a lane's elements, found by running `fragmentProbe`
    /// on first use. The kernels in matmul.metal keep their fragments in registers in one of two layouts,
    /// and a GPU that uses neither runs none of them. The same probe checks the optional wider INT8
    /// product, which the kernels use only when it puts its elements as they expect.
    func probeFragments() -> FragmentSupport {
        guard #available(macOS 26.0, *), device.supportsFamily(.apple7) else {
            return .unknown
        }

        // A toolchain that cannot build the wider probe can still use the original products.
        return runFragmentProbe(includeDepth32: true) ?? runFragmentProbe(includeDepth32: false) ?? .unknown
    }

    @available(macOS 26.0, *)
    private func runFragmentProbe(includeDepth32: Bool) -> FragmentSupport? {
        do {
            let options = MTLCompileOptions()
            options.languageVersion = .version4_0
            options.preprocessorMacros = [
                "MMH3_PROBE_DEPTH_32": NSNumber(value: includeDepth32 ? 1 : 0),
            ]
            let library = try device.makeLibrary(source: fragmentProbe, options: options)
            guard let function = library.makeFunction(name: "fragment_probe"),
                  let output = device.makeBuffer(
                      length: fragmentProbeValues * MemoryLayout<Int32>.stride,
                      options: .storageModeShared
                  ),
                  let commands = queue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder()
            else {
                return nil
            }

            let pipeline = try device.makeComputePipelineState(function: function)
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(output, offset: 0, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            guard commands.status == .completed else {
                return nil
            }

            let values = UnsafeBufferPointer(
                start: output.contents().bindMemory(to: Int32.self, capacity: fragmentProbeValues),
                count: fragmentProbeValues
            )
            let layout = [FragmentLayout.consecutive, .pairs].first {
                $0.matches(values, products: 0 ..< 4)
            } ?? .unknown
            let depth32 = includeDepth32 && layout == .consecutive && layout.matches(values, products: 4 ..< 5)
            return FragmentSupport(layout: layout, int8Depth32: depth32)
        } catch {
            return nil
        }
    }

    @available(macOS 26.0, *)
    private func tensorKernels() throws -> MTLLibrary {
        if let tensorLibrary {
            return tensorLibrary
        }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        options.preprocessorMacros = [
            "FRAGMENT_PAIRS": NSNumber(value: fragmentLayout == .pairs ? 1 : 0),
            "MMH3_INT8_DEPTH_32": NSNumber(value: fragments.int8Depth32 ? 1 : 0),
        ]

        let library = try device.makeLibrary(source: tensorSource, options: options)
        tensorLibrary = library
        return library
    }

    func optionalSIMDPipeline(
        _ name: String, in library: MTLLibrary, width: Int
    ) -> MTLComputePipelineState? {
        guard let function = library.makeFunction(name: name),
              let state = try? device.makeComputePipelineState(function: function),
              state.threadExecutionWidth == 32, width <= state.maxTotalThreadsPerThreadgroup
        else {
            return nil
        }
        return state
    }

    private func makePipeline(
        key: String, in library: MTLLibrary
    ) throws -> (state: MTLComputePipelineState, split: GridSplit?) {
        // A library can export an optional function that the driver cannot specialise.
        // Keep the fallback pipeline paired with its original grid.
        let layout: GridSplit? = switch key {
        case "mpp_attention_unmasked_128", "mpp_attention_unmasked_64", "mpp_sparse_attention_128": (2, 128)
        case "mpp_int8_inside", "mpp_int8_halves_inside", "mpp_int8_qkv_per_head_64", "mpp_video_convolution": (4, 256)
        case "mpp_int8_short", "mpp_int8_halves_short": (8, 256)
        case "mpp_int8_qkv_inside": (2, 256)
        default: nil
        }
        if let layout, fragmentLayout == .consecutive,
           let state = optionalSIMDPipeline(key + "_split", in: library, width: layout.logicalWidth / layout.parts)
        {
            return (state, layout)
        }
        if key == "mpp_fp16_weights_plain" {
            if let state = optionalSIMDPipeline(key, in: library, width: 256) {
                return (state, nil)
            }
            return try makePipeline(key: "mpp_fp16_weights", in: library)
        }
        guard let function = library.makeFunction(name: key) else {
            throw BridgeError.message("Missing Metal kernel: \(key)")
        }
        return try (device.makeComputePipelineState(function: function), nil)
    }

    func makePipeline(key: String) throws -> (state: MTLComputePipelineState, split: GridSplit?) {
        guard key.hasPrefix("mpp_") else {
            return try makePipeline(key: key, in: library)
        }
        guard #available(macOS 26.0, *), device.supportsFamily(.apple7) else {
            throw BridgeError.message("MPP TensorOps requires macOS 26 and an Apple silicon GPU")
        }
        guard fragmentLayout != .unknown else {
            throw BridgeError.message("MPP TensorOps lay out their fragments where the kernels do not expect")
        }

        // The probe checks indices. Compiling the actual product can still fail, either
        // in the shared tensor library or when Metal specialises an INT8 pipeline.
        do {
            return try makePipeline(key: key, in: tensorKernels())
        } catch where fragments.int8Depth32 && (tensorLibrary == nil || key.hasPrefix("mpp_int8")) {
            disableInt8Depth32()
            return try makePipeline(key: key, in: tensorKernels())
        }
    }

    func command() throws -> MTLCommandBuffer {
        if let executionError {
            throw executionError
        }

        if let pending {
            return pending
        }

        guard let command = queue.makeCommandBuffer() else {
            throw BridgeError.message("No Metal command buffer")
        }

        pending = command
        return command
    }

    func endActiveEncoder() {
        if let encoder = activeEncoder {
            encoder.endEncoding()
            activeEncoder = nil
            activePipeline = nil
        }
    }

    func computeEncoder() throws -> MTLComputeCommandEncoder {
        if let activeEncoder {
            return activeEncoder
        }
        let command = try command()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw BridgeError.message("Could not create Metal compute command")
        }
        activeEncoder = encoder
        activePipeline = nil
        return encoder
    }

    /// Commits the batch being encoded, if any, without waiting for it, and waits for the oldest
    /// batches until no more than `limit` are in flight.
    func flush(leaving limit: Int) throws {
        endActiveEncoder()
        if let executionError {
            throw executionError
        }

        if let command = pending {
            pending = nil
            operations = 0
            startingBatch = false
            allocatedSinceSync = 0
            submissions += 1
            command.commit()
            inFlight.append(command)
        }

        while inFlight.count > limit {
            try finishOldest()
        }
    }

    func synchronize() throws {
        try flush(leaving: 0)
        lastSync = submissions
        allocatedSinceSync = 0
        startingBatch = true
    }

    private func finishOldest() throws {
        do {
            try complete(inFlight.removeFirst())
        } catch {
            executionError = error
            throw error
        }
    }

    func reapCompleted() throws {
        while let first = inFlight.first, first.status == .completed || first.status == .error {
            try finishOldest()
        }
    }

    func encoded() throws {
        try reapCompleted()
        operations += 1
        // Submit early after a sync so weight reads can overlap. A fast GPU can finish a small
        // batch before the CPU encodes the next one, so completion must not reset this threshold.
        let batchLimit = startingBatch ? 16 : 128
        if operations >= batchLimit {
            try flush(leaving: inFlightLimit)
        }
    }

    func recycle(_ buffer: MTLBuffer) {
        let bytes = buffer.length
        guard bytes <= poolLimit, buffer.label != weightsLabel, executionError == nil else {
            return
        }
        if bytes > poolLimit - pooledBytes || pool.count >= Self.poolEntries {
            // Keep large scratch buffers across neighbouring blocks. Do not evict anything
            // when the protected entries would keep the incoming buffer out anyway.
            var victims: [Int] = []
            var available = poolLimit - pooledBytes
            for index in pool.indices {
                let entry = pool[index]
                if entry.readyAfter > lastSync, entry.bytes >= syncBudget / 2 { continue }
                victims.append(index)
                available += entry.bytes
                if available >= bytes { break }
            }
            guard !victims.isEmpty, available >= bytes else {
                return
            }
            for index in victims.reversed() { pool.remove(at: index) }
            pooledBytes = poolLimit - available
        }
        // Pending work will be the next submission. Even evicted buffers stay alive until
        // the last command using them completes.
        let readyAfter = submissions + (pending == nil ? 0 : 1)
        pool.append(Released(buffer: buffer, bytes: bytes, readyAfter: readyAfter))
        pooledBytes += bytes
    }

    private var completed: UInt64 {
        submissions - UInt64(inFlight.count)
    }

    private func makeRoom(for bytes: Int, within share: Int) {
        // Queued reads may still pin other entries. A sync can make them useful again.
        while device.currentAllocatedSize > share - bytes,
              let index = pool.firstIndex(where: { $0.readyAfter <= completed })
        {
            pooledBytes -= pool.remove(at: index).bytes
        }
    }

    private func take(_ bytes: Int, access: Access) -> MTLBuffer? {
        // Device allocations are hazard tracked on one serial queue. Another GPU command can
        // follow a queued read immediately. A host write must wait for that submission.
        // Large misses can force a submission. Choose the smallest fit and never
        // use more than twice the requested space. Host buffers need the exact length.
        var ceiling = bytes
        if access == .flexible, bytes >= syncBudget / 2, bytes < poolLimit {
            ceiling = min(poolLimit, 2 * bytes)
        }
        var best: Int?
        for index in pool.indices.reversed() {
            let entry = pool[index]
            if access == .host, entry.readyAfter > completed { continue }
            if entry.bytes < bytes || entry.bytes > ceiling { continue }
            best = index
            if entry.bytes == bytes { break }
            ceiling = entry.bytes - 1
        }
        guard let index = best else {
            return nil
        }
        pooledBytes -= pool[index].bytes
        reuses += 1
        return pool.remove(at: index).buffer
    }

    // The host counts live buffers. Released ones can still occupy pages in the
    // pool or in an unfinished command when a new shape or mapped weight arrives.
    func reclaim(for bytes: Int, limit: UInt64, access: Access?) throws -> MTLBuffer? {
        let share = Int(min(device.recommendedMaxWorkingSetSize, limit == 0 ? .max : limit))
        makeRoom(for: bytes, within: share)
        if device.currentAllocatedSize > share - bytes, pending != nil || !inFlight.isEmpty {
            try synchronize()
            if let access, let hit = take(bytes, access: access) { return hit }
            makeRoom(for: bytes, within: share)
        }
        return nil
    }

    func allocate(_ bytes: Int, access: Access, limit: UInt64) throws -> MTLBuffer? {
        if let executionError { throw executionError }
        try reapCompleted()
        guard bytes > 0, bytes <= device.maxBufferLength else {
            return nil
        }
        if let hit = take(bytes, access: access) { return hit }

        if pending != nil || !inFlight.isEmpty, allocatedSinceSync + bytes > syncBudget {
            try flush(leaving: 1)
            if let hit = take(bytes, access: access) { return hit }
        }

        if let hit = try reclaim(for: bytes, limit: limit, access: access) { return hit }
        var fresh = device.makeBuffer(length: bytes, options: .storageModeShared)
        if fresh == nil, pending != nil || !inFlight.isEmpty || !pool.isEmpty {
            try synchronize()
            if let hit = take(bytes, access: access) { return hit }
            pool.removeAll(keepingCapacity: true)
            pooledBytes = 0
            fresh = device.makeBuffer(length: bytes, options: .storageModeShared)
        }
        guard let fresh else {
            return nil
        }
        allocations += 1
        allocatedSinceSync += bytes
        peakBytes = max(peakBytes, UInt64(device.currentAllocatedSize))
        return fresh
    }

    deinit {
        // Complete outstanding work even when unwinding an earlier Rust error.
        try? synchronize()
        pooled(-pooledBytes)
        free(name)
    }
}

/// Writes where the cooperative tensors of the 16 × 32 × 16 products in matmul.metal put each lane's
/// elements: for the left operand, the right one and the destination, with b transposed and not, in
/// FP16 and INT8, a lane's capacity and then each element's two indices. A fifth product probes the
/// wider 16 × 32 × 32 INT8 product when `MMH3_PROBE_DEPTH_32` is set.
private let fragmentProbeElements = 32
private let fragmentProbeStride = 1 + 2 * fragmentProbeElements
private let fragmentProbe = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int PROBE_STRIDE = \(fragmentProbeStride), PROBE_ELEMENTS = \(fragmentProbeElements);

template <typename T> void put(device int *out, ushort lane, thread T &tensor) {
    device int *o = out + lane * PROBE_STRIDE;
    const int capacity = int(tensor.get_capacity());
    o[0] = capacity;
    for (ushort i = 0; i < PROBE_ELEMENTS && i < capacity; ++i) {
        auto index = tensor.get_multidimensional_index(i);
        o[1 + i * 2] = int(index[0]);
        o[2 + i * 2] = int(index[1]);
    }
}

template <bool TRANSPOSE, typename A, typename B, typename C, int K = 16>
void probe(device int *out, ushort lane) {
    constexpr auto desc = matmul2d_descriptor(16, 32, K, false, TRANSPOSE, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
    auto destination = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, C>();
    put(out, lane, left);
    put(out + 32 * PROBE_STRIDE, lane, right);
    put(out + 64 * PROBE_STRIDE, lane, destination);
}

kernel void fragment_probe(device int *out [[buffer(0)]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    probe<true, half, half, float>(out, lane);
    probe<false, half, half, float>(out + 96 * PROBE_STRIDE, lane);
    probe<true, int8_t, int8_t, int>(out + 192 * PROBE_STRIDE, lane);
    probe<false, int8_t, int8_t, int>(out + 288 * PROBE_STRIDE, lane);
#if MMH3_PROBE_DEPTH_32
    probe<true, int8_t, int8_t, int, 32>(out + 384 * PROBE_STRIDE, lane);
#endif
}
"""

/// Five products of three tensors of 32 lanes, each a capacity and up to 32 pairs of indices.
private let fragmentProbeValues = 5 * 3 * 32 * fragmentProbeStride

/// The original layout and whether to use the wider INT8 product.
private struct FragmentSupport {
    let layout: FragmentLayout
    var int8Depth32: Bool

    static let unknown = FragmentSupport(layout: .unknown, int8Depth32: false)
}

/// Where the kernels in matmul.metal expect the cooperative tensors to put a lane's elements, as
/// FRAGMENT_PAIRS there says.
enum FragmentLayout {
    /// Columns c to c + 3 of a lane's rows r and r + 8, as on GPUs with the Neural Accelerators.
    case consecutive
    /// Columns c, c + 1, c + 8 and c + 9, as on the GPUs before them.
    case pairs
    case unknown

    func matches(_ values: UnsafeBufferPointer<Int32>, products: Range<Int>) -> Bool {
        for product in products {
            let transposed = product % 2 == 0
            for role in 0 ..< 3 {
                // Only the fifth product doubles the depth. The two input fragments then
                // follow one another along x because its right operand is transposed.
                let block = role == 0 ? 8 : 16
                let capacity = product == 4 && role != 2 ? block * 2 : block
                for lane in 0 ..< 32 {
                    let at = ((product * 3 + role) * 32 + lane) * fragmentProbeStride
                    guard values[at] == capacity else {
                        return false
                    }

                    for i in 0 ..< capacity {
                        let (x, y) = index(role: role, transposed: transposed, lane: lane, element: i % block)
                        guard values[at + 1 + i * 2] == x + Int32(i / block * 16),
                              values[at + 2 + i * 2] == y
                        else {
                            return false
                        }
                    }
                }
            }
        }

        return true
    }

    /// The two indices get_multidimensional_index gives the element i of a lane in the left
    /// operand (role 0), the right one (1) or the destination (2), as matmul.metal's
    /// fragment_coord, fragment_column, fragment_of and element_of place it.
    private func index(role: Int, transposed: Bool, lane: Int, element i: Int) -> (Int32, Int32) {
        let pairs = self == .pairs
        let row = (lane & 16) >> 2 | (lane >> 1) & 3
        let column = pairs ? (lane & 1) * 2 + (lane >> 3 & 1) * 4 : (lane & 1) * 4 + (lane >> 3 & 1) * 8
        func place(_ e: Int) -> (x: Int, y: Int) {
            let j = e & 3
            return (column + (pairs ? (j & 1) + (j >> 1) * 8 : j), row + (e >> 2) * 8)
        }

        if role == 0 {
            let at = place(i)
            return (Int32(at.x), Int32(at.y))
        }

        let f = pairs ? (i >> 2) & 1 : i >> 3
        let at = place(pairs ? (i >> 3) << 2 | (i & 3) : i & 7)
        if role == 1, transposed {
            return pairs ? (Int32(at.y), Int32(at.x + 16 * f)) : (Int32(at.x), Int32(at.y + 16 * f))
        }

        return (Int32(at.x + 16 * f), Int32(at.y))
    }
}

private enum BridgeError: Error {
    case message(String)
}

private final class ErrorMessage {
    let pointer: UnsafeMutablePointer<CChar>
    let outOfMemory: Bool

    init(_ message: String, outOfMemory: Bool) {
        pointer = strdup(message)!
        self.outOfMemory = outOfMemory
    }

    deinit {
        free(pointer)
    }
}

private func fail(_ error: Error, outOfMemory: Bool = false) -> Int32 {
    Thread.current.threadDictionary["mmh3.metal.error"] = ErrorMessage(
        String(describing: error), outOfMemory: outOfMemory
    )
    return -1
}

private func context(_ pointer: UnsafeMutableRawPointer) -> Context {
    Unmanaged<Context>.fromOpaque(pointer).takeUnretainedValue()
}

/// Runs `body` with this context to itself. The lock is not recursive, so it is taken here at the
/// edge and nowhere inside: a call that synchronizes on its way already holds it.
private func locked<T>(_ pointer: UnsafeMutableRawPointer, _ body: (Context) -> T) -> T {
    let ctx = context(pointer)
    ctx.lock.lock()
    defer { ctx.lock.unlock() }
    return body(ctx)
}

/// A read-only byte range inside a shared `MTLBuffer`, such as one tensor inside a memory-mapped
/// checkpoint. Retains its parent `MTLBuffer` until the slice and every command reading it finish.
private final class SubBuffer {
    let buffer: MTLBuffer
    let offset: Int
    let length: Int

    init(buffer: MTLBuffer, offset: Int, length: Int) {
        self.buffer = buffer
        self.offset = offset
        self.length = length
    }
}

private func resolveBuffer(_ pointer: UnsafeMutableRawPointer) -> (MTLBuffer, Int) {
    let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
    if let sub = object as? SubBuffer {
        return (sub.buffer, sub.offset)
    }
    return (object as! MTLBuffer, 0)
}

private func complete(_ command: MTLCommandBuffer) throws {
    command.waitUntilCompleted()
    guard command.status == .completed else {
        throw command.error ?? BridgeError.message("Metal command failed")
    }
}

@_cdecl("mmh3_metal_error")
func metalError() -> UnsafePointer<CChar>? {
    (Thread.current.threadDictionary["mmh3.metal.error"] as? ErrorMessage).map {
        UnsafePointer($0.pointer)
    }
}

/// Whether the last failure on this thread was the device having no memory left, which a caller
/// holding memory it could let go of can do something about.
@_cdecl("mmh3_metal_out_of_memory")
func metalOutOfMemory() -> Bool {
    (Thread.current.threadDictionary["mmh3.metal.error"] as? ErrorMessage)?.outOfMemory ?? false
}

@_cdecl("mmh3_metal_create")
func metalCreate(_ source: UnsafePointer<CChar>, _ tensorSource: UnsafePointer<CChar>)
    -> UnsafeMutableRawPointer?
{
    autoreleasepool {
        do {
            return try Unmanaged.passRetained(
                Context(source: String(cString: source), tensorSource: String(cString: tensorSource))
            )
            .toOpaque()
        } catch {
            _ = fail(error)
            return nil
        }
    }
}

@_cdecl("mmh3_metal_destroy")
func metalDestroy(_ pointer: UnsafeMutableRawPointer) {
    Unmanaged<Context>.fromOpaque(pointer).release()
}

@_cdecl("mmh3_metal_name")
func metalName(_ pointer: UnsafeMutableRawPointer) -> UnsafePointer<CChar> {
    UnsafePointer(context(pointer).name)
}

@_cdecl("mmh3_metal_synchronize")
func metalSynchronize(_ pointer: UnsafeMutableRawPointer) -> Int32 {
    submit(pointer, wait: true)
}

@_cdecl("mmh3_metal_submit")
func metalSubmit(_ pointer: UnsafeMutableRawPointer) -> Int32 {
    submit(pointer, wait: false)
}

private func submit(_ pointer: UnsafeMutableRawPointer, wait: Bool) -> Int32 {
    autoreleasepool {
        locked(pointer) { ctx in
            do {
                if wait {
                    try ctx.synchronize()
                } else {
                    try ctx.flush(leaving: ctx.inFlightLimit)
                    try ctx.reapCompleted()
                }
                return 0
            } catch {
                return fail(error)
            }
        }
    }
}

/// What one process may fill of this device and what it has filled, which is what a caller asking
/// whether another checkpoint fits has to go on. It takes no context: the numbers belong to the
/// device, and every context here computes on the system default one.
@_cdecl("mmh3_metal_memory_info")
func metalMemoryInfo(_ output: UnsafeMutablePointer<UInt64>) -> Int32 {
    autoreleasepool {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return fail(BridgeError.message("No Metal GPU is available"))
        }

        poolLock.lock()
        let pooledBytes = pooledEverywhere
        poolLock.unlock()
        output[0] = device.recommendedMaxWorkingSetSize
        output[1] = UInt64(max(device.currentAllocatedSize - pooledBytes, 0))
        return 0
    }
}

func metalPoolLimits(_ pointer: UnsafeMutableRawPointer, _ output: UnsafeMutablePointer<UInt64>) {
    locked(pointer) { ctx in
        output[0] = UInt64(ctx.poolLimit)
        output[1] = UInt64(Context.poolEntries)
    }
}

@_cdecl("mmh3_metal_stats")
func metalStats(_ pointer: UnsafeMutableRawPointer, _ output: UnsafeMutablePointer<UInt64>) {
    locked(pointer) { ctx in
        output[0] = ctx.submissions
        output[1] = ctx.allocations
        output[2] = ctx.reuses
        output[3] = ctx.peakBytes
    }
}

private enum Access {
    case host
    case scratch
    case flexible
}

@_cdecl("mmh3_metal_alloc")
func metalAlloc(
    _ pointer: UnsafeMutableRawPointer, _ bytes: Int, _ data: UnsafeRawPointer?, _ limit: UInt64
)
    -> UnsafeMutableRawPointer?
{
    allocate(pointer, bytes, data, access: .host, capacity: nil, limit: limit)
}

@_cdecl("mmh3_metal_scratch")
func metalScratch(
    _ pointer: UnsafeMutableRawPointer, _ bytes: Int, _ capacity: UnsafeMutablePointer<Int>?, _ limit: UInt64
)
    -> UnsafeMutableRawPointer?
{
    allocate(
        pointer, bytes, nil, access: capacity == nil ? .scratch : .flexible, capacity: capacity, limit: limit
    )
}

private func allocate(
    _ pointer: UnsafeMutableRawPointer, _ bytes: Int, _ data: UnsafeRawPointer?,
    access: Access, capacity: UnsafeMutablePointer<Int>?, limit: UInt64
) -> UnsafeMutableRawPointer? {
    autoreleasepool {
        locked(pointer) { ctx in
            let result: MTLBuffer
            do {
                guard let allocation = try ctx.allocate(bytes, access: access, limit: limit) else {
                    _ = fail(
                        BridgeError.message("Metal buffer allocation failed (\(bytes) bytes)"),
                        outOfMemory: true
                    )
                    return nil
                }
                result = allocation
                capacity?.pointee = allocation.length
            } catch {
                _ = fail(error)
                return nil
            }

            if let data {
                result.contents().copyMemory(from: data, byteCount: bytes)
                // A model's weights go back to the device with the model rather than into the pool.
                result.label = weightsLabel
            } else {
                result.label = nil
            }

            return Unmanaged.passRetained(result as AnyObject).toOpaque()
        }
    }
}

@_cdecl("mmh3_metal_storage")
func metalStorage(_ pointer: UnsafeMutableRawPointer, _ length: Int, _ weight: Bool)
    -> UnsafeMutableRawPointer?
{
    // The bridge to MTLBuffer can retain the allocation until an outer worker pool drains.
    autoreleasepool {
        let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
        guard let buffer = object as? MTLBuffer, buffer.storageMode == .shared, length == buffer.length else {
            return nil
        }
        if weight {
            buffer.label = weightsLabel
        }
        return buffer.contents()
    }
}

/// A buffer over `bytes` of host memory at `address`, whole pages, which the GPU reads where they
/// lie. Metal calls `release` with `owner` once it lets go of the buffer, after the last command
/// that reads it; so does this call when it cannot make the buffer.
@_cdecl("mmh3_metal_wrap")
func metalWrap(
    _ pointer: UnsafeMutableRawPointer, _ address: UnsafeMutableRawPointer, _ bytes: Int,
    _ release: @escaping @convention(c) (UnsafeRawPointer?) -> Void, _ owner: UnsafeRawPointer?,
    _ limit: UInt64
) -> UnsafeMutableRawPointer? {
    autoreleasepool {
        locked(pointer) { ctx in
            do {
                if let error = ctx.executionError { throw error }
                if limit != 0 {
                    try ctx.reapCompleted()
                    _ = try ctx.reclaim(for: bytes, limit: limit, access: nil)
                }
            } catch {
                release(owner)
                _ = fail(error)
                return nil
            }

            guard let result = ctx.device.makeBuffer(
                bytesNoCopy: address, length: bytes, options: .storageModeShared,
                deallocator: { _, _ in release(owner) }
            ) else {
                release(owner)
                _ = fail(
                    BridgeError.message("Metal could not use \(bytes) bytes of host memory"),
                    outOfMemory: true
                )
                return nil
            }

            // Weights, which go back to the device with the model rather than into the pool.
            result.label = weightsLabel
            ctx.peakBytes = max(ctx.peakBytes, UInt64(ctx.device.currentAllocatedSize))
            return Unmanaged.passRetained(result as AnyObject).toOpaque()
        }
    }
}

// Both drain what they autorelease: a buffer over host memory must go when its last owner lets go,
// since its memory is handed out again only then, and these are called from threads with no pool.
@_cdecl("mmh3_metal_free")
func metalFree(_ ctx: UnsafeMutableRawPointer, _ pointer: UnsafeMutableRawPointer) {
    autoreleasepool {
        let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeRetainedValue()
        if let allocation = object as? MTLBuffer {
            locked(ctx) { $0.recycle(allocation) }
        }
    }
}

@_cdecl("mmh3_metal_max_buffer_length")
func metalMaxBufferLength(_ pointer: UnsafeMutableRawPointer) -> UInt64 {
    UInt64(context(pointer).device.maxBufferLength)
}

@_cdecl("mmh3_metal_slice")
func metalSlice(
    _ pointer: UnsafeMutableRawPointer, _ offset: Int, _ bytes: Int
) -> UnsafeMutableRawPointer? {
    autoreleasepool {
        let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
        let base: MTLBuffer
        let baseOffset: Int
        let parentLength: Int
        if let sub = object as? SubBuffer {
            base = sub.buffer
            baseOffset = sub.offset
            parentLength = sub.length
        } else {
            base = object as! MTLBuffer
            baseOffset = 0
            parentLength = base.length
        }
        guard offset >= 0, bytes > 0, offset <= parentLength, bytes <= parentLength - offset else {
            _ = fail(BridgeError.message("Invalid Metal buffer slice (\(bytes) bytes at \(offset))"))
            return nil
        }
        let sub = SubBuffer(buffer: base, offset: baseOffset + offset, length: bytes)
        return Unmanaged.passRetained(sub as AnyObject).toOpaque()
    }
}

@_cdecl("mmh3_metal_read")
func metalRead(_ pointer: UnsafeMutableRawPointer, _ output: UnsafeMutableRawPointer, _ bytes: Int) {
    autoreleasepool {
        let (buf, offset) = resolveBuffer(pointer)
        output.copyMemory(from: buf.contents().advanced(by: offset), byteCount: bytes)
    }
}

private func sparseScoreBytes(
    _ key: String, buffers: Int, parameters: UnsafeRawPointer, bytes: Int
) throws -> Int? {
    let layout: (buffers: Int, words: Int)
    switch key {
    case "sol_route": layout = (9, 8)
    case "vsa_select": layout = (7, 6)
    case "veda_select": layout = (7, 4)
    default: return nil
    }
    let word = MemoryLayout<UInt32>.stride
    guard buffers == layout.buffers, bytes >= layout.words * word else {
        throw BridgeError.message("Invalid sparse selection arguments")
    }
    // Veda scores only the video tiles, excluding the global suffix.
    let tiles = parameters.loadUnaligned(as: UInt32.self)
    let veda = key == "veda_select"
    let scored = veda ? parameters.loadUnaligned(fromByteOffset: word, as: UInt32.self) : tiles
    guard tiles > 0, scored <= tiles, scored <= 4096,
          !veda || parameters.loadUnaligned(fromByteOffset: 2 * word, as: UInt32.self) <= scored
    else {
        throw BridgeError.message("Invalid sparse selection tile range")
    }
    // Metal requires a non-empty multiple of 16 bytes even for an all-global Veda window.
    return max(16, (Int(scored) * MemoryLayout<Float>.stride + 15) & ~15)
}

@_cdecl("mmh3_metal_dispatch")
func metalDispatch(
    _ pointer: UnsafeMutableRawPointer, _ name: UnsafePointer<CChar>,
    _ buffers: UnsafePointer<UnsafeMutableRawPointer>, _ count: Int,
    _ parameters: UnsafeRawPointer, _ bytes: Int, _ threads: Int, _ groupSize: Int, _ groups: Bool
) -> Int32 {
    autoreleasepool {
        locked(pointer) { ctx in
            do {
                let baseKey = String(cString: name)
                let (key, preferredWidth): (String, Int?) =
                    if baseKey == "rotate_pack_linear_input" || baseKey == "rotate_pack_int8",
                    groups, groupSize == 256, bytes >= MemoryLayout<UInt32>.stride {
                        switch parameters.loadUnaligned(as: UInt32.self) {
                        case ...2048:
                            (baseKey == "rotate_pack_linear_input"
                                ? "rotate_pack_linear_input_narrow"
                                : "rotate_pack_int8_narrow", 256)
                        case ...16384:
                            (baseKey == "rotate_pack_linear_input"
                                ? "rotate_pack_linear_input_wide"
                                : "rotate_pack_int8_wide", 512)
                        default:
                            (baseKey, nil)
                        }
                    } else {
                        (baseKey, nil)
                    }
                let pipeline: MTLComputePipelineState
                let split: GridSplit?
                let groupWidth: Int?
                let specialized = ctx.specializedDispatch(
                    key: baseKey, buffers: count, parameters: parameters, bytes: bytes,
                    threads: threads, groupSize: groupSize, groups: groups
                )
                if let specialized {
                    (pipeline, split, groupWidth) = (specialized.pipeline, nil, specialized.groupWidth)
                } else if let cached = ctx.pipelines[key] {
                    (pipeline, split, groupWidth) = cached
                } else {
                    if let preferredWidth,
                       let candidate = ctx.optionalSIMDPipeline(key, in: ctx.library, width: preferredWidth)
                    {
                        (pipeline, split, groupWidth) = (candidate, nil, preferredWidth)
                    } else if key != baseKey, let cachedBase = ctx.pipelines[baseKey] {
                        (pipeline, split, groupWidth) = cachedBase
                    } else {
                        (pipeline, split) = try ctx.makePipeline(key: baseKey)
                        groupWidth = nil
                        if key != baseKey {
                            ctx.pipelines[baseKey] = (pipeline, split, groupWidth)
                        }
                    }
                    ctx.pipelines[key] = (pipeline, split, groupWidth)
                }

                guard
                    !(baseKey.hasPrefix("attention_") || baseKey.hasPrefix("mpp_") || baseKey.hasPrefix("rotate_pack_") || baseKey.hasPrefix("add_norm_pack"))
                    || pipeline.threadExecutionWidth == 32
                else {
                    throw BridgeError.message("\(baseKey) requires 32-thread SIMD groups")
                }

                let parts = split?.parts ?? 1
                if let split, !groups || groupSize != split.logicalWidth || threads < 0 || threads > Int(UInt32.max) / parts {
                    throw BridgeError.message("Invalid split Metal grid")
                }
                let width = groupWidth ?? (groupSize / parts)
                guard width <= pipeline.maxTotalThreadsPerThreadgroup else {
                    throw BridgeError.message("Could not create Metal compute command")
                }
                let scoreBytes = try sparseScoreBytes(baseKey, buffers: count, parameters: parameters, bytes: bytes)
                if scoreBytes != nil, !groups || width != 256 || pipeline.threadExecutionWidth != 32 {
                    throw BridgeError.message("Invalid sparse selection grid")
                }
                let encoder = try ctx.computeEncoder()

                if ctx.activePipeline !== pipeline {
                    encoder.setComputePipelineState(pipeline)
                    ctx.activePipeline = pipeline
                }
                for i in 0 ..< count {
                    let (buf, offset) = resolveBuffer(buffers[i])
                    encoder.setBuffer(buf, offset: offset, index: i)
                }

                if let scoreBytes {
                    encoder.setThreadgroupMemoryLength(scoreBytes, index: 0)
                }
                encoder.setBytes(parameters, length: bytes, index: count)
                let grid = MTLSize(width: specialized?.gridThreads ?? threads * parts, height: 1, depth: 1)
                let group = MTLSize(width: width, height: 1, depth: 1)
                if groups {
                    encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
                } else {
                    encoder.dispatchThreads(grid, threadsPerThreadgroup: group)
                }

                try ctx.encoded()
                return 0
            } catch {
                return fail(error)
            }
        }
    }
}

@_cdecl("mmh3_metal_matmul")
func metalMatmul(
    _ pointer: UnsafeMutableRawPointer, _ a: UnsafeMutableRawPointer,
    _ b: UnsafeMutableRawPointer, _ c: UnsafeMutableRawPointer, _ m: Int, _ n: Int, _ k: Int,
    _ stride: Int, _ offset: Int, _ halfInputs: Bool
) -> Int32 {
    autoreleasepool {
        locked(pointer) { ctx in
            do {
                let elementBytes = halfInputs ? 2 : 4
                let inputType: MPSDataType = halfInputs ? .float16 : .float32
                let (aBuf, aOff) = resolveBuffer(a)
                let (bBuf, bOff) = resolveBuffer(b)
                let (cBuf, cOff) = resolveBuffer(c)
                let left = MPSMatrix(
                    buffer: aBuf, offset: aOff,
                    descriptor: MPSMatrixDescriptor(
                        rows: m, columns: k, rowBytes: k * elementBytes, dataType: inputType
                    )
                )
                let right = MPSMatrix(
                    buffer: bBuf, offset: bOff,
                    descriptor: MPSMatrixDescriptor(
                        rows: n, columns: k, rowBytes: k * elementBytes, dataType: inputType
                    )
                )
                let result = MPSMatrix(
                    buffer: cBuf, offset: cOff + offset * 4,
                    descriptor: MPSMatrixDescriptor(
                        rows: m, columns: n, rowBytes: stride * 4, dataType: .float32
                    )
                )
                let key = "\(m)/\(n)/\(k)/\(halfInputs)"
                let multiply: MPSMatrixMultiplication

                if let cached = ctx.products[key] {
                    multiply = cached
                } else {
                    multiply = MPSMatrixMultiplication(
                        device: ctx.device, transposeLeft: false, transposeRight: true,
                        resultRows: m, resultColumns: n, interiorColumns: k, alpha: 1, beta: 0
                    )
                    ctx.products[key] = multiply
                }

                ctx.endActiveEncoder()
                let command = try ctx.command()
                multiply.encode(
                    commandBuffer: command, leftMatrix: left, rightMatrix: right, resultMatrix: result
                )
                try ctx.encoded()
                return 0
            } catch {
                return fail(error)
            }
        }
    }
}

@_cdecl("mmh3_metal_supports_tensor_ops")
func metalSupportsTensorOps(_ pointer: UnsafeMutableRawPointer) -> Bool {
    locked(pointer) { $0.fragmentLayout != .unknown }
}

// Compile separately so that an unsupported 32 KiB tile cannot disable the other products.
@_cdecl("mmh3_metal_supports_picture_qkv")
func metalSupportsPictureQKV(_ pointer: UnsafeMutableRawPointer, _ source: UnsafePointer<CChar>) -> Bool {
    autoreleasepool {
        locked(pointer) { ctx in
            let key = "mpp_picture_qkv"
            if ctx.triedPictureQKV {
                return ctx.pipelines[key] != nil
            }
            ctx.triedPictureQKV = true
            guard #available(macOS 26.0, *), ctx.fragmentLayout == .consecutive,
                  ctx.device.maxThreadgroupMemoryLength >= 32 * 1024
            else {
                return false
            }
            let options = MTLCompileOptions()
            options.languageVersion = .version4_0
            options.mathMode = .safe
            guard let library = try? ctx.device.makeLibrary(source: String(cString: source), options: options),
                  let state = ctx.optionalSIMDPipeline(key, in: library, width: 256)
            else {
                return false
            }
            ctx.pipelines[key] = (state, nil, 256)
            return true
        }
    }
}
