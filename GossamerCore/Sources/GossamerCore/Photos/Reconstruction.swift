import Foundation
import Metal
import simd

/// Where each photo was taken and what its lens did, plus the points that tie them together. Everything training needs
/// besides the photos, at any size.
public struct Reconstruction: Sendable
{
    public var shots: [Shot]
    public var points: [ColmapScene.Point]
    /// Of a moving splat whose cameras moved too, how each did. Otherwise empty.
    public var paths: [CameraPath] = []
    /// Photos whose place could not be found.
    public var leftOut: [LeftOut]
    /// Median distance in pixels between a detail and where its point projects, in photos of at most 1600 pixels.
    public var medianError: Float
    /// With less support than this, a camera is in doubt.
    var leastSupport = 30
    /// What moved the cameras here from the space of the tool that they came from, if one did. Splats go back there when they are saved.
    public var origin: Placement?

    /// How much the photos' brightness was evened out at most, as a share. 0 if they agreed already.
    public var largestColorChange: Float { shots.map { simd_reduce_max(simd_max($0.gain, 1 / $0.gain)) - 1 }.max() ?? 0 }

    /// Whether the cameras came from a file and nobody compared them with the photos yet
    public var needsCheck = false

    public func doubt(_ shot: Shot) -> Doubt?
    {
        if shot.fits == false
        {
            return .misplaced
        }
        let usual = shots.map(\.support).sorted()[shots.count / 2]
        if shot.support < max(usual / 5, leastSupport)
        {
            return .fewPoints
        }
        return simd_reduce_max(simd_max(shot.gain, 1 / shot.gain)) > 2 ? .exposure : nil
    }

    public var unplaced: [Int] { leftOut.map(\.photo) }
    /// The farthest any pixel moves when the lenses are corrected, as a share of the photo's width. 0 if none needs it.
    public var largestCorrection: Float
    {
        shots.map { $0.distortion == Distortion() ? 0 : $0.distortion.largestShift($0.camera) / Float($0.camera.width) }.max() ?? 0
    }
}
