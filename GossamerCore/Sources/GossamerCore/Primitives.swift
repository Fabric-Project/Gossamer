import Metal

/// Prefix sum and stable radix sort on the GPU.
public final class Primitives
{
    static let scanBlock = 1024
    static let sortBlock = 2048

    let gpu: GPU
    private let reduce, scan, histogram, scatter: MTLComputePipelineState

    public convenience init(device: MTLDevice) throws
    {
        try self.init(gpu: GPU(device: device))
    }

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        reduce = try gpu.pipeline("scanReduce", in: "Primitives")
        scan = try gpu.pipeline("scanBlocks", in: "Primitives")
        histogram = try gpu.pipeline("sortHistogram", in: "Primitives")
        scatter = try gpu.pipeline("sortScatter", in: "Primitives")
    }

    public func exclusiveSum(_ values: [UInt32]) throws -> [UInt32]
    {
        let input = try gpu.upload(values, as: "values")
        try gpu.run("scan") { try $0.compute { try encodeExclusiveSum($0, input, into: input, count: values.count) } }
        return input.array(of: UInt32.self, count: values.count)
    }

    public func sort(keys: [UInt32], values: [UInt32], bits: Int) throws -> (keys: [UInt32], values: [UInt32])
    {
        precondition(keys.count == values.count)
        let k = try gpu.upload(keys, as: "keys")
        let v = try gpu.upload(values, as: "values")
        var sorted = (keys: k, values: v)
        try gpu.run("sort") { try $0.compute { sorted = try encodeSort($0, keys: k, values: v, count: keys.count, bits: bits) } }
        return (sorted.keys.array(of: UInt32.self, count: keys.count), sorted.values.array(of: UInt32.self, count: keys.count))
    }

    /// `output` may be `input`.
    func encodeExclusiveSum(
        _ encoder: MTLComputeCommandEncoder, _ input: MTLBuffer, into output: MTLBuffer,
        count: Int, level: Int = 0
    ) throws
    {
        let blocks = (count + Self.scanBlock - 1) / Self.scanBlock
        let sums = try gpu.buffer("scan.level\(level)", length: blocks * 4)
        if blocks > 1
        {
            encoder.set(reduce, [0: input, 1: sums])
            encoder.setValue(count, index: 2)
            encoder.setThreadgroupMemoryLength(32, index: 0)
            encoder.dispatch(groups: blocks, threads: 256)
            try encodeExclusiveSum(encoder, sums, into: sums, count: blocks, level: level + 1)
        }
        encoder.set(scan, [0: input, 1: output, 3: sums])
        encoder.setValue(count, index: 2)
        encoder.setValue(blocks > 1 ? 1 : 0, index: 4)
        encoder.setThreadgroupMemoryLength(32, index: 0)
        encoder.dispatch(groups: blocks, threads: 256)
    }

    /// Sorts by the low `bits` of the keys. Overwrites the inputs, and returns the buffers that hold the result.
    func encodeSort(
        _ encoder: MTLComputeCommandEncoder, keys: MTLBuffer, values: MTLBuffer, count: Int,
        bits: Int
    ) throws -> (keys: MTLBuffer, values: MTLBuffer)
    {
        let blocks = (count + Self.sortBlock - 1) / Self.sortBlock
        let counts = try gpu.buffer("sort.histogram", length: max(blocks, 1) * 256 * 4)
        let prefix = keys.label ?? "sort"
        var source = (keys: keys, values: values)
        var target = (
            keys: try gpu.buffer(prefix + ".spareKeys", length: count * 4),
            values: try gpu.buffer(prefix + ".spareValues", length: count * 4)
        )
        for shift in stride(from: 0, to: bits, by: 8)
        {
            encoder.set(histogram, [0: source.keys, 1: counts])
            encoder.setValue(count, index: 2)
            encoder.setValue(shift, index: 3)
            encoder.setThreadgroupMemoryLength(1024, index: 0)
            encoder.dispatch(groups: blocks, threads: 256)
            try encodeExclusiveSum(encoder, counts, into: counts, count: blocks * 256)
            encoder.set(scatter, [0: source.keys, 1: target.keys, 4: source.values, 5: target.values, 6: counts])
            encoder.setValue(count, index: 2)
            encoder.setValue(shift, index: 3)
            encoder.setThreadgroupMemoryLength(4096, index: 0)
            encoder.dispatch(groups: blocks, threads: 256)
            swap(&source, &target)
        }
        return source
    }
}
