import Dispatch
import Foundation
import Metal
import simd

public struct TrainingOptions: Sendable
{
    public var loss = LossWeights(l1: 0, l2: 6, dssim: 1)
    /// See `RenderSettings.coverage`.
    public var coverage: Float = 0.7
    public var seed: UInt64 = 0
    /// At least the 1000 of InstantGS. With more, every phase gets longer by as much.
    public var steps = 1000
    /// Learns what the cameras did to the light, so that the splats show none of it. See `PPISP`.
    public var learnsCameras = false
    /// Learns how far the cameras are from where they were found. See `CameraPoses`. For movies: photos gain at most 0.1 dB.
    public var adjustsCameras = false
    /// The share of splats that each view does without by the end of training, chosen at random each time. None can then count on others to hide
    /// what it gets wrong, as splats do that only look right from where photos were taken (DropGaussian, CVPR 2025). Nil for `usualDropout` with
    /// fewer than `manyCameras`, and none with more, which don't need it. All frames of a movie count as one camera.
    public var dropout: Float?
    public static let usualDropout: Float = 0.3, manyCameras = 50
    /// Learns how far the clocks of the cameras are off, where they filmed something that moves. See `CameraTiming`. Nil to do so
    /// for movies whose cameras don't share a clock.
    public var learnsTiming: Bool?
    /// The highest degree of spherical harmonics, from 0 for colors that look the same from everywhere to 3.
    public var degree = 3
    /// How many splats to aim for, or nil for as many as the photos ask for.
    public var splats: Int?
    /// From 0 to 1: a quarter to four times as many splats as the photos ask for, which is 0.5. Goes no further than memory allows.
    public var density = 0.5
    /// Never more splats than this, whatever the photos ask for. A phone has less memory than the system says.
    public var mostSplats: Int?
    /// Multiplies a still splat's opacity each time a view sees it, so that only splats the photos keep asking for stay. Helps where
    /// cameras are few; 4C4D uses about 0.997. Moving splats never fade, or people would be see-through.
    public var fade: Float = 1
    /// How much it counts if splats are nearer or farther than depth maps say, where there are any
    public var depth: Float = 0
    public init() {}

    /// Steps per photo that show each photo 14 times. With few photos, quality improves up to 50 times, but gets worse at 180.
    public static let usualStepsPerPhoto = 4.0, mostStepsPerPhoto = 14.0
    public static let mostSteps = 10_000
    /// With so many photos, views in between still gain at 50 steps per photo, where Truck and Bonsai hardly get better anymore.
    public static let plentyOfPhotos = 100, mostStepsPerPhotoOfPlenty = 50.0, mostStepsWithPlenty = 50_000
    /// The most that is worth offering
    public static func mostSteps(photos: Int) -> Int
    {
        let (perPhoto, most) = photos < plentyOfPhotos ? (mostStepsPerPhoto, mostSteps) : (mostStepsPerPhotoOfPlenty, mostStepsWithPlenty)
        return min(max(Int(Double(photos) * perPhoto), 1000), most)
    }
    public static func steps(photos: Int, perPhoto: Double = usualStepsPerPhoto, most: Int = mostSteps) -> Int
    {
        min(max(Int((Double(photos) * perPhoto / 100).rounded()) * 100, 1000), most)
    }
    /// How often training looks at each photo.
    public static func looks(steps: Int, photos: Int) -> Double
    {
        Double(steps) * Schedule.photosPerIteration / Double(max(photos, 1))
    }
    /// How many times as many splats as the photos ask for.
    public static func splatShare(density: Double) -> Double
    {
        pow(4, 2 * min(max(density, 0), 1) - 1)
    }

    func dropout(cameras: Int) -> Float
    {
        min(max(dropout ?? (cameras < Self.manyCameras ? Self.usualDropout : 0), 0), 0.9)
    }

    public var renderSettings: RenderSettings
    {
        var settings = RenderSettings()
        settings.coverage = coverage
        return settings
    }
}
