import Metal

/// Prefix sum and stable radix sort on the GPU.
public final class Primitives
{
    static let scanBlock = 1024
    static let sortBlock = 2048
    /// The key of what a sort may leave out. Matches Primitives.metal.
    static let dropped = UInt32.max

    let gpu: GPU
    private let reduce, scan, histogram, scatter, droppingHistogram, droppingScatter: MTLComputePipelineState
    /// Fills the table of a `WorkPlan`
    let planWork: MTLComputePipelineState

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
        let constants = MTLFunctionConstantValues()
        var drops = true
        constants.setConstantValue(&drops, type: .bool, index: 0)
        droppingHistogram = try gpu.pipeline("sortHistogram", in: "Primitives", constants: constants)
        droppingScatter = try gpu.pipeline("sortScatter", in: "Primitives", constants: constants)
        planWork = try gpu.pipeline("planWork", in: "Primitives")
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

    /// Sorts only what has a key other than `dropped`.
    func sortKept(keys: [UInt32], values: [UInt32]) throws -> [UInt32]
    {
        let k = try gpu.upload(keys, as: "keys")
        let v = try gpu.upload(values, as: "values")
        let kept = keys.count { $0 != Self.dropped }
        let counted = try gpu.upload([UInt32(kept)], as: "kept")
        var sorted = v
        try gpu.run("sort") {
            try $0.compute { encoder in
                var plan = try makePlan()
                let sort = planSort(&plan, most: keys.count)
                plan.encode(encoder, planWork, counted: counted)
                sorted = try encodeSort(encoder, keys: k, values: v, count: keys.count, kept: sort)
            }
        }
        return sorted.array(of: UInt32.self, count: kept)
    }

    /// `output` may be `input`.
    func encodeExclusiveSum(_ encoder: MTLComputeCommandEncoder, _ input: MTLBuffer, into output: MTLBuffer, count: Int) throws
    {
        try encodeExclusiveSum(encoder, input, into: output, Self.levels(count)[...])
    }

    private static func levels(_ count: Int) -> [Workload]
    {
        var levels = [Workload(count: count, block: scanBlock)]
        while levels.last!.blocks > 1
        {
            levels.append(Workload(count: levels.last!.blocks, block: scanBlock))
        }
        return levels
    }

    /// Each of the `levels` adds up the blocks of the one before.
    func encodeExclusiveSum(_ encoder: MTLComputeCommandEncoder, _ input: MTLBuffer, into output: MTLBuffer, _ levels: ArraySlice<Workload>)
        throws
    {
        let work = levels.first!
        let above = levels.dropFirst()
        let sums = try gpu.buffer("scan.level\(levels.startIndex)", length: work.blocks * 4)
        if !above.isEmpty
        {
            encoder.set(reduce, [0: input, 1: sums])
            encoder.setThreadgroupMemoryLength(32, index: 0)
            work.dispatch(encoder, threads: 256, countIndex: 2)
            try encodeExclusiveSum(encoder, sums, into: sums, above)
        }
        encoder.set(scan, [0: input, 1: output, 3: sums])
        encoder.setValue(above.isEmpty ? 0 : 1, index: 4)
        encoder.setThreadgroupMemoryLength(32, index: 0)
        work.dispatch(encoder, threads: 256, countIndex: 2)
    }

    // MARK: Sorting

    /// Sorts by the low `bits` of the keys. Overwrites the inputs, and returns the buffers that hold the result.
    func encodeSort(_ encoder: MTLComputeCommandEncoder, keys: MTLBuffer, values: MTLBuffer, count: Int, bits: Int) throws -> (
        keys: MTLBuffer, values: MTLBuffer
    )
    {
        var buffers = try SortBuffers(gpu, keys: keys, values: values, count: count)
        let work = Workload(count: count, block: Self.sortBlock)
        let sums = Self.levels(work.blocks * 256)
        for shift in stride(from: 0, to: bits, by: 8)
        {
            try encodePass(encoder, &buffers, shift: shift, work, sums)
        }
        return buffers.source
    }

    /// What sorting does once the first pass has dropped things
    struct KeptSort
    {
        fileprivate let work: Workload
        fileprivate let sums: [Workload]
    }

    func makePlan() throws -> WorkPlan
    {
        WorkPlan(table: try gpu.buffer("work plan", length: WorkPlan.tableLength))
    }

    func planSort(_ plan: inout WorkPlan, most: Int) -> KeptSort
    {
        let work = plan.add(most: most, block: Self.sortBlock)
        return KeptSort(work: work, sums: plan.addSum(most: work.blocks, source: plan.last, times: 256))
    }

    /// Sorts by all 32 bits, leaving out what has the key `dropped`. The first pass drops it, so that others have less to do. The plan of `kept`
    /// must have been encoded, for as many as remain. Overwrites the inputs, and returns the values.
    func encodeSort(_ encoder: MTLComputeCommandEncoder, keys: MTLBuffer, values: MTLBuffer, count: Int, kept: KeptSort) throws -> MTLBuffer
    {
        var buffers = try SortBuffers(gpu, keys: keys, values: values, count: count)
        let all = Workload(count: count, block: Self.sortBlock)
        try encodePass(encoder, &buffers, shift: 0, all, Self.levels(all.blocks * 256), drops: true)
        for shift in [8, 16, 24]
        {
            try encodePass(encoder, &buffers, shift: shift, kept.work, kept.sums)
        }
        return buffers.source.values
    }

    /// `sums` are the levels of the sum over all counts of digits.
    private func encodePass(
        _ encoder: MTLComputeCommandEncoder, _ buffers: inout SortBuffers, shift: Int, _ work: Workload, _ sums: [Workload], drops: Bool = false
    ) throws
    {
        let (source, target) = (buffers.source, buffers.target)
        encoder.set(drops ? droppingHistogram : histogram, [0: source.keys, 1: buffers.counts])
        encoder.setValue(shift, index: 3)
        encoder.setThreadgroupMemoryLength(1024, index: 0)
        work.dispatch(encoder, threads: 256, countIndex: 2)
        try encodeExclusiveSum(encoder, buffers.counts, into: buffers.counts, sums[...])
        encoder.set(
            drops ? droppingScatter : scatter, [0: source.keys, 1: target.keys, 4: source.values, 5: target.values, 6: buffers.counts])
        encoder.setValue(shift, index: 3)
        encoder.setThreadgroupMemoryLength(4096, index: 0)
        work.dispatch(encoder, threads: 256, countIndex: 2)
        buffers.turn()
    }
}
