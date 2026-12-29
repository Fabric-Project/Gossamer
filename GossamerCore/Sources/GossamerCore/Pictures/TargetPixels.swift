import Metal

/// Pixels to compare a render with: in memory, or in a file until they are needed
enum TargetPixels: @unchecked Sendable
{ // Buffers are never written once they are in here.
    case memory(MTLBuffer)
    case file(PictureFile, PictureFile.Place)

    /// What is in memory is given as it is.
    func buffer() throws -> MTLBuffer
    {
        switch self
        {
        case .memory(let buffer): buffer
        case .file(let file, let place): try file.read(place)
        }
    }
}
