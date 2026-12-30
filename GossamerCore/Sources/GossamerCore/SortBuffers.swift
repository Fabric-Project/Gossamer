import Metal

/// Where a sort reads and writes. The two take turns.
struct SortBuffers
{
    typealias Pair = (keys: MTLBuffer, values: MTLBuffer)

    private(set) var source, target: Pair
    /// How many keys of each block have each digit
    let counts: MTLBuffer

    init(_ gpu: GPU, keys: MTLBuffer, values: MTLBuffer, count: Int) throws
    {
        source = (keys, values)
        target = (
            try gpu.buffer((keys.label ?? "sort") + ".spareKeys", length: count * 4),
            try gpu.buffer((values.label ?? "sort") + ".spareValues", length: count * 4)
        )
        let blocks = (count + Primitives.sortBlock - 1) / Primitives.sortBlock
        counts = try gpu.buffer("sort.histogram", length: max(blocks, 1) * 256 * 4)
    }

    mutating func turn()
    {
        swap(&source, &target)
    }
}
