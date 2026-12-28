import Foundation
import Metal
import simd

/// What several fixed cameras filmed at the same moments, and points to start from.
public struct MovingScene: Sendable
{
    public var points: [Point]
    /// Seconds between the moments that have points.
    public var pointInterval: Float
    public var frameCount: Int, frameRate: Double

    public init(points: [Point], pointInterval: Float, frameCount: Int, frameRate: Double)
    {
        self.points = points
        self.pointInterval = pointInterval
        self.frameCount = frameCount
        self.frameRate = frameRate
    }

    /// Still splats for what never moves. The others start at rest, and last about as long as it is to the next points.
    func start() -> (splats: [Splat], motion: [Motion])
    {
        func cloud(_ points: [Point]) -> [ColmapScene.Point]
        {
            points.map { .init(position: $0.position, color: $0.color) }
        }
        var splats = initialSplats(cloud(points.filter { $0.time == nil }))
        var motion = [Motion](repeating: .still, count: splats.count)
        for (time, group) in Dictionary(grouping: points.filter { $0.time != nil }, by: { $0.time! }).sorted(by: { $0.key < $1.key })
        {
            let new = initialSplats(cloud(group), box: false)
            splats += new
            motion += [Motion](repeating: Motion(velocity: .zero, time: time, logDuration: log(pointInterval)), count: new.count)
        }
        return (splats, motion)
    }
}
