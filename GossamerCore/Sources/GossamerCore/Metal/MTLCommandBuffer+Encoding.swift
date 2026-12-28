import Metal

extension MTLCommandBuffer
{
    /// Dispatches in the closure run one after another, or all at once if they are `concurrent`, except across memory barriers.
    func compute(_ dispatchType: MTLDispatchType = .serial, _ encode: (MTLComputeCommandEncoder) throws -> Void) throws
    {
        guard let encoder = makeComputeCommandEncoder(dispatchType: dispatchType) else
        {
            throw GossamerError.gpu("no compute encoder")
        }
        defer { encoder.endEncoding() }
        try encode(encoder)
    }

    func copy(_ source: MTLBuffer, to target: MTLBuffer, at offset: Int = 0, length: Int) throws
    {
        try blit { $0.copy(from: source, sourceOffset: 0, to: target, destinationOffset: offset, size: length) }
    }

    func clear(_ buffer: MTLBuffer, offset: Int = 0, length: Int) throws
    {
        guard length > 0 else
        {
            return
        }
        try blit { $0.fill(buffer: buffer, range: offset..<offset + length, value: 0) }
    }

    private func blit(_ encode: (MTLBlitCommandEncoder) -> Void) throws
    {
        guard let encoder = makeBlitCommandEncoder() else
        {
            throw GossamerError.gpu("no blit encoder")
        }
        encode(encoder)
        encoder.endEncoding()
    }
}
