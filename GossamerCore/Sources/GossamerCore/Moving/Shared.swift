import Metal
import simd

/// Numbers in GPU memory, as a collection.
struct Shared<Element>: RandomAccessCollection, @unchecked Sendable
{ // Never written once somebody has it.
    let buffer: MTLBuffer
    let count: Int
    private let pointer: UnsafePointer<Element>

    init(_ buffer: MTLBuffer, count: Int)
    {
        precondition(count * MemoryLayout<Element>.stride <= buffer.length)
        self.buffer = buffer
        self.count = count
        pointer = UnsafePointer(buffer.contents().assumingMemoryBound(to: Element.self))
    }

    var startIndex: Int { 0 }
    var endIndex: Int { count }
    subscript(i: Int) -> Element
    {
        precondition(i >= 0 && i < count)
        return pointer[i]
    }
}
