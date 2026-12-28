import Metal

extension MTLBuffer
{
    func array<Element>(of type: Element.Type, count: Int) -> [Element]
    {
        let elements = contents().bindMemory(to: Element.self, capacity: count)
        return Array(UnsafeBufferPointer(start: elements, count: count))
    }
}
