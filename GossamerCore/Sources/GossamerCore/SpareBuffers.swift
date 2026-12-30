import Metal

/// Buffers that training no longer needs, for new ones to use. Memory that was used before is much quicker to write to, because the system
/// has to provide and clear new memory page by page.
final class SpareBuffers
{
    /// Phones are short of memory.
    static var isWorthwhile: Bool
    {
        #if os(macOS)
            true
        #else
            false
        #endif
    }

    private let device: MTLDevice
    private let isEnabled: Bool
    /// Once more than this is allocated in all, nothing is kept.
    private let mostAllocated: Int
    private var buffers: [MTLBuffer] = []

    init(device: MTLDevice, isEnabled: Bool = SpareBuffers.isWorthwhile, mostAllocated: Int? = nil)
    {
        self.device = device
        self.isEnabled = isEnabled
        self.mostAllocated = mostAllocated ?? Int(device.recommendedMaxWorkingSetSize / 2)
    }

    var bytes: Int
    {
        buffers.reduce(0) { $0 + $1.length }
    }

    /// Whether there is memory for old and new arrays at the same time
    var hasRoom: Bool
    {
        isEnabled && device.currentAllocatedSize <= mostAllocated
    }

    /// The GPU must be done with it, or whoever takes it must only write to it on the GPU, later.
    func keep(_ buffer: MTLBuffer)
    {
        guard hasRoom else
        {
            forget()
            return
        }
        buffers.append(buffer)
    }

    /// At least `length` bytes, with anything in them
    func take(length: Int) throws -> MTLBuffer
    {
        if let spare = smallest(length: length)
        {
            return buffers.remove(at: spare)
        }
        // The number of splats mostly grows, so leave room to use it again.
        let roomyLength = isEnabled ? length + length / 4 : length
        guard let buffer = autoreleasepool(invoking: { device.makeBuffer(length: roomyLength, options: .storageModeShared) }) else
        {
            throw GossamerError.gpu("cannot allocate \(roomyLength) bytes for splats")
        }
        return buffer
    }

    func forget()
    {
        buffers = []
    }

    private func smallest(length: Int) -> Int?
    {
        let suitable = buffers.indices.filter { (length...2 * length).contains(buffers[$0].length) }
        return suitable.min { buffers[$0].length < buffers[$1].length }
    }
}
