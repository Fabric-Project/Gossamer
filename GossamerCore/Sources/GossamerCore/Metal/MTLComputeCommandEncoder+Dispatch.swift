import Metal

extension MTLComputeCommandEncoder
{
    func set(_ pipeline: MTLComputePipelineState, _ buffers: [Int: MTLBuffer], offsets: [Int: Int] = [:])
    {
        setComputePipelineState(pipeline)
        for (index, buffer) in buffers
        {
            setBuffer(buffer, offset: offsets[index] ?? 0, index: index)
        }
    }

    func setValue(_ value: Int, index: Int)
    {
        setConstant(UInt32(value), index: index)
    }

    func setConstant<Constant: BitwiseCopyable>(_ constant: Constant, index: Int)
    {
        var constant = constant
        setBytes(&constant, length: MemoryLayout<Constant>.stride, index: index)
    }

    func dispatch(groups: Int, threads: Int)
    {
        guard groups > 0 else
        {
            return
        }
        dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    func dispatch(threads: Int)
    {
        guard threads > 0 else
        {
            return
        }
        dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}
