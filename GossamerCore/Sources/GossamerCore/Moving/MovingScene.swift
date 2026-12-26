import Foundation
import Metal
import simd

/// What several fixed cameras filmed at the same moments, and points to start from.
public struct MovingScene: Sendable {
    /// `time` is when a point was there, in seconds since the first frame, or nil for what never moves.
    public struct Point: Sendable {
        public var position: SIMD3<Float>, color: SIMD3<UInt8>, time: Float?
        public init(position: SIMD3<Float>, color: SIMD3<UInt8>, time: Float?) { (self.position, self.color, self.time) = (position, color, time) }
    }

    public var points: [Point]
    /// Seconds between the moments that have points.
    public var pointInterval: Float
    public var frameCount: Int, frameRate: Double

    public init(points: [Point], pointInterval: Float, frameCount: Int, frameRate: Double) {
        (self.points, self.pointInterval, self.frameCount, self.frameRate) = (points, pointInterval, frameCount, frameRate)
    }

    /// Still splats for what never moves. The others start at rest, and last about as long as it is to the next points.
    func start() -> (splats: [Splat], motion: [Motion]) {
        func cloud(_ points: [Point]) -> [ColmapScene.Point] { points.map { .init(position: $0.position, color: $0.color) } }
        var splats = initialSplats(cloud(points.filter { $0.time == nil })), motion = [Motion](repeating: .still, count: splats.count)
        for (time, group) in Dictionary(grouping: points.filter { $0.time != nil }, by: { $0.time! }).sorted(by: { $0.key < $1.key }) {
            let new = initialSplats(cloud(group), box: false)
            splats += new
            motion += [Motion](repeating: Motion(velocity: .zero, time: time, logDuration: log(pointInterval)), count: new.count)
        }
        return (splats, motion)
    }
}

extension Trainer {
    /// Learns from `count` photos of a moving scene, whose cameras say when they were taken. `photo` is asked for one at a time.
    public convenience init(device: MTLDevice, scene: MovingScene, photos count: Int, options: TrainingOptions, photo: (Int) throws -> (Photo, Camera)) throws {
        let gpu = try GPU(device: device), processor = try ImageProcessor(gpu: gpu)
        let photos = try (0..<count).map { i in
            try autoreleasepool { let (image, camera) = try photo(i); return TrainingPhoto(image: try processor.upload(image), camera: camera) }
        }
        try self.init(gpu: gpu, scene: scene, photos: photos, options: options)
    }

    convenience init(gpu: GPU, scene: MovingScene, photos: [TrainingPhoto], depths: [DepthMap] = [], options: TrainingOptions) throws {
        let (splats, motion) = scene.start()
        try self.init(gpu: gpu, photos: photos, splats: splats, motion: motion, depths: depths, options: options)
        // From half a frame to longer than the scene
        // With few cameras, a splat can grow into a sheet across the whole scene that no training camera minds.
        state.longestScale = ColmapScene.radius(of: photos.map(\.camera))
        state.durations = 0.5 / Float(scene.frameRate)...max(2 * Float(Double(scene.frameCount) / scene.frameRate), 0.5)
    }

    /// Splats that move or fade.
    public var movingCount: Int { state.model.paths.count { !$0.isStill } }
}
