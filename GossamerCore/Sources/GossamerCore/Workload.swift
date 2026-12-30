import Metal

/// How many things a shader handles, and in how many groups of threads. The CPU knows both, or only the most there can be while the GPU finds out itself.
struct Workload
{
    /// One entry of the table that the GPU fills: groups along x, y and z, then the count. Matches `Work` in Primitives.metal.
    static let entryStride = 4 * 4

    let count, blocks: Int
    /// Where the GPU says how many there really are
    private let table: MTLBuffer?
    private let entry: Int

    init(count: Int, block: Int)
    {
        self.count = count
        blocks = (count + block - 1) / block
        table = nil
        entry = 0
    }

    init(most: Int, block: Int, table: MTLBuffer, entry: Int)
    {
        count = most
        blocks = (most + block - 1) / block
        self.table = table
        self.entry = entry
    }

    /// Runs the shader that was set, with the count at `index`.
    func dispatch(_ encoder: MTLComputeCommandEncoder, threads: Int, countIndex index: Int)
    {
        guard let table else
        {
            encoder.setValue(count, index: index)
            encoder.dispatch(groups: blocks, threads: threads)
            return
        }
        let offset = entry * Self.entryStride
        encoder.setBuffer(table, offset: offset + 3 * 4, index: index)
        encoder.dispatchThreadgroups(
            indirectBuffer: table, indirectBufferOffset: offset, threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
}
