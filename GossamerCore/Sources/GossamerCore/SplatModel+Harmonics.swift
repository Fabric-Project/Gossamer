import Metal

/// Harmonics have 16 bits on the GPU, for they are most of what training has to move. Files and the rest of the app have 32.
extension SplatModel
{
    /// Matches `Rest` in Common.metal: 45 numbers, and 2 unused bytes that make it a multiple of 4
    static let restStride = 92

    /// `restCount` floats for each of these splats
    func harmonics(_ splats: Range<Int>) -> [Float]
    {
        [Float](unsafeUninitializedCapacity: splats.count * Self.restCount) { buffer, filled in
            nonisolated(unsafe) let output = buffer
            nonisolated(unsafe) let bytes = rest.contents()
            concurrentChunks(splats.count) { chunk in
                for index in chunk
                {
                    let halves = Self.halves(bytes, splats.lowerBound + index)
                    for k in 0..<Self.restCount
                    {
                        output[index * Self.restCount + k] = Float(halves[k])
                    }
                }
            }
            filled = splats.count * Self.restCount
        }
    }

    static func write(_ harmonics: [Float], to buffer: MTLBuffer)
    {
        nonisolated(unsafe) let bytes = buffer.contents()
        concurrentChunks(harmonics.count / restCount) { chunk in
            for splat in chunk
            {
                let halves = halves(bytes, splat)
                for k in 0..<restCount
                {
                    halves[k] = Float16(harmonics[splat * restCount + k])
                }
            }
        }
    }

    static func halves(_ bytes: UnsafeMutableRawPointer, _ splat: Int) -> UnsafeMutablePointer<Float16>
    {
        (bytes + splat * restStride).assumingMemoryBound(to: Float16.self)
    }
}
