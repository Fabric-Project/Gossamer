import Foundation
import Metal

/// The finished splat of a project, with all that is needed to show it, export it and train it further. The splats themselves are in a file of
/// their own, as they were in memory: what each looks like, then the harmonics, then the motions.
public struct SavedSplat: Codable, Sendable
{
    static let fileName = "splats.bin"
    static let bytesPerSplat = (Splat.floatCount + SplatModel.restCount + Motion.floatCount) * 4

    public let count: Int
    /// The highest degree of the harmonics
    public let degree: Int
    /// What the cameras did to the light. A .ply only has that mixed into its colors.
    let look: PPISP.Learned?
    /// Of a splat that moves
    public let clip: Clip?
    public let results: Results
}
