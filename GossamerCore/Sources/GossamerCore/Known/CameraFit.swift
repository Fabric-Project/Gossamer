/// Known cameras with the photos that they belong to
public struct CameraFit: Sendable
{
    public let reconstruction: Reconstruction
    /// How many of the photos have a camera
    public let matched, total: Int
    /// Cameras whose photo isn't there
    public let withoutPhoto: Int
    /// Only parts of the names agree, as with another take of the same cameras.
    public let isGuess: Bool
    /// Pixels that a lens is off at most, for Gossamer's own is simpler
    public let lensError: Double
}
