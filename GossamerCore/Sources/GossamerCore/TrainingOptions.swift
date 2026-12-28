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
    /// The highest degree of spherical harmonics, from 0 for colors that look the same from everywhere to 3.
    public var degree = 3
    /// How many splats to aim for, or nil for as many as the photos ask for.
    public var splats: Int?
    /// From 0 to 1: a quarter to four times as many splats as the photos ask for, which is 0.5. Goes no further than memory allows.
    public var density = 0.5
    public init() {}

    /// Steps per photo that show each photo 14 times. Quality still improves up to 50 times, but gets worse at 180.
    public static let usualStepsPerPhoto = 4.0, mostStepsPerPhoto = 14.0
    public static func steps(photos: Int, perPhoto: Double = usualStepsPerPhoto) -> Int
    {
        min(max(Int((Double(photos) * perPhoto / 100).rounded()) * 100, 1000), 10_000)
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

    public var renderSettings: RenderSettings
    {
        var settings = RenderSettings()
        settings.coverage = coverage
        return settings
    }
}
