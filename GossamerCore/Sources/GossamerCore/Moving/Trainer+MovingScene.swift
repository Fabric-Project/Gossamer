import Foundation
import Metal
import simd

extension Trainer
{
    /// Learns from `count` photos of a moving scene, whose cameras say when they were taken. `photo` is asked for one at a time.
    public convenience init(
        device: MTLDevice, scene: MovingScene, photos count: Int, options: TrainingOptions, photo: (Int) throws -> (Photo, Camera)
    ) throws
    {
        let gpu = try GPU(device: device)
        let processor = try ImageProcessor(gpu: gpu)
        let photos = try (0..<count).map { i in
            try autoreleasepool {
                let (image, camera) = try photo(i)
                return TrainingPhoto(image: try processor.upload(image), camera: camera)
            }
        }
        try self.init(gpu: gpu, scene: scene, photos: photos, options: options)
    }

    convenience init(gpu: GPU, scene: MovingScene, photos: [TrainingPhoto], depths: [DepthMap] = [], options: TrainingOptions) throws
    {
        let (splats, motion) = scene.start()
        try self.init(gpu: gpu, photos: photos, splats: splats, motion: motion, depths: depths, options: options)
        learnTiming(limit: 1 / scene.frameRate)
        // From half a frame to longer than the scene
        // With few cameras, a splat can grow into a sheet across the whole scene that no training camera minds.
        state.longestScale = ColmapScene.radius(of: photos.map(\.camera))
        state.durations = 0.5 / Float(scene.frameRate)...max(2 * Float(Double(scene.frameCount) / scene.frameRate), 0.5)
    }

    /// Splats that move or fade.
    public var movingCount: Int { state.model.paths.count { !$0.isStill } }
}
