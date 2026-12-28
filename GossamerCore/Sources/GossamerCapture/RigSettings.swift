import Foundation

/// What the main phone decides for all.
public struct RigSettings: Codable, Sendable, Equatable
{
    /// The camera next to the wide one, if the phone can run it. Ultra wide shows more of the scene, and its frames are easier to place.
    public var second = Second.ultraWide
    public var frameRate = 30
    /// Exposures are at most 1/`shutter` s, for blurred frames are no use.
    public var shutter = 120
    public init() {}
}
