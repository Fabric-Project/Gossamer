/// Half floats as floats, row by row without gaps. Infinite where they are 0 or not a number.
public func distances(_ from: UnsafeRawPointer, width: Int, height: Int, rowBytes: Int) -> [Float]
{
    [Float](unsafeUninitializedCapacity: width * height) { to, count in
        for y in 0..<height
        {
            let row = (from + y * rowBytes).assumingMemoryBound(to: UInt16.self)
            for x in 0..<width
            {
                let value = Float(Float16(bitPattern: row[x]))
                to[y * width + x] = value > 0 ? value : .infinity
            }
        }
        count = width * height
    }
}
