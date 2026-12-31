import Metal

/// What there is to do for as many things as the GPU counted. One small shader works all of it out before the rest runs.
struct WorkPlan
{
    /// Matches `WorkStep` in Primitives.metal. The count is `times` as many as were counted, or as the entry `source` has groups, `plus` some more.
    private struct Step
    {
        var source: Int32
        var times, plus, block: UInt32
    }

    private let table: MTLBuffer
    private var steps: [Step] = []

    init(table: MTLBuffer)
    {
        self.table = table
    }

    /// Room for this many entries is always enough.
    static let tableLength = 16 * Workload.entryStride

    /// Of `most` counted things at most
    mutating func add(most: Int, times: Int = 1, plus: Int = 0, block: Int) -> Workload
    {
        add(source: -1, most: most, times: times, plus: plus, block: block)
    }

    /// The levels of a prefix sum over `times` numbers per counted thing, or per group of `source`
    mutating func addSum(most: Int, source: Int = -1, times: Int = 1, plus: Int = 0) -> [Workload]
    {
        var levels = [add(source: source, most: most, times: times, plus: plus, block: Primitives.scanBlock)]
        while levels.last!.blocks > 1
        {
            levels.append(add(source: steps.count - 1, most: levels.last!.blocks, times: 1, plus: 0, block: Primitives.scanBlock))
        }
        return levels
    }

    /// The number of the last entry, for `source`
    var last: Int { steps.count - 1 }

    private mutating func add(source: Int, most: Int, times: Int, plus: Int, block: Int) -> Workload
    {
        precondition((steps.count + 1) * Workload.entryStride <= Self.tableLength)
        steps.append(Step(source: Int32(source), times: UInt32(times), plus: UInt32(plus), block: UInt32(block)))
        return Workload(most: most * times + plus, block: block, table: table, entry: steps.count - 1)
    }

    /// Must run after `counted` is there, and before anything that was added.
    func encode(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, counted: MTLBuffer)
    {
        encoder.set(pipeline, [0: counted, 1: table])
        encoder.setBytes(steps, length: steps.count * MemoryLayout<Step>.stride, index: 2)
        encoder.setValue(steps.count, index: 3)
        encoder.dispatch(groups: 1, threads: 1)
    }
}
