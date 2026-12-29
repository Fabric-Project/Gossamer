import CoreVideo
import Foundation
import GossamerTracking
import Metal
import simd

/// Runs `PoseTracker` while filming. The GPU makes the small pictures, for the camera's may be compressed in a way that only it can read, and nothing waits
/// for them on the thread that asks.
public final class PoseFollower: @unchecked Sendable
{ // The tracker belongs to `queue`, everything else is only used by the caller.
    private let gpu: GPU, shrink: MTLComputePipelineState, textures: CVMetalTextureCache
    private let queue = DispatchQueue(label: "graphics.fabric.gossamer.poses", qos: .userInitiated), free = DispatchSemaphore(value: 3)
    private var tracker = PoseTracker()
    /// Depth of frames that the tracker hasn't seen yet
    private var waiting: [(depth: DepthPicture, seconds: Double)] = []

    public init(device: MTLDevice) throws
    {
        gpu = try GPU(device: device, isSimple: true)
        shrink = try gpu.pipeline("shrink", in: "Frames")
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
        guard let cache else
        {
            throw GossamerError.gpu("no texture cache")
        }
        textures = cache
    }

    /// Forgets where the phone was.
    public func reset()
    {
        queue.async {
            self.tracker = PoseTracker()
            self.waiting = []
        }
    }

    /// What LiDAR measured at `seconds`, as half floats. May come before its frame, or a few frames later, as iOS sees fit.
    public func measured(_ pixels: CVPixelBuffer, seconds: Double)
    {
        let depth = CaptureFile.picture(pixels, .zero)
        queue.async { [self] in
            waiting.append((depth, seconds))
            settle()
        }
    }

    private func settle()
    {
        waiting.removeAll { tracker.compare(with: $0.depth, at: $0.seconds) }
        if waiting.count > 8
        {
            waiting.removeFirst(waiting.count - 8)
        } // Their frames were left out
    }

    /// `focal` and `center` are in the frame's pixels, and `seconds` count like those of `motion`, which needs to reach the time of the frame. Leaves the frame
    /// out if it can't keep up. `done` runs on another thread.
    public func follow(
        _ pixels: CVPixelBuffer, seconds: Double, focal: SIMD2<Float>, center: SIMD2<Float>, _ motion: [MotionSample],
        _ done: @escaping @Sendable (PoseSample) -> Void
    )
    {
        let w = CVPixelBufferGetWidthOfPlane(pixels, 0)
        let h = CVPixelBufferGetHeightOfPlane(pixels, 0)
        let cell = PoseTracker.cell(w)
        let small = SIMD2(w / cell, h / cell)
        guard let turn = PoseTracker.turn(motion, at: seconds), free.wait(timeout: .now()) == .success else
        {
            return
        }
        var made: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textures, pixels, nil, .r8Unorm, w, h, 0, &made)
        guard let made, let texture = CVMetalTextureGetTexture(made),
            let buffer = gpu.device.makeBuffer(length: small.x * small.y, options: .storageModeShared),
            let commands = try? gpu.makeCommands(), let encoder = commands.makeComputeCommandEncoder()
        else
        {
            free.signal()
            return
        }
        encoder.setTexture(texture, index: 0)
        encoder.set(shrink, [0: buffer])
        encoder.setValue(small.x, index: 1)
        encoder.setValue(cell, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: small.x, height: small.y, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        encoder.endEncoding()
        let lease = TextureLease(made)
        nonisolated(unsafe) let kept = buffer
        commands.addCompletedHandler { [self] commands in
            lease.end()
            let isDone = commands.status == .completed
            queue.async { [self] in
                defer { free.signal() }
                guard isDone else
                {
                    return
                }
                let bytes = [UInt8](UnsafeRawBufferPointer(start: kept.contents(), count: small.x * small.y))
                let pose = tracker.add(
                    GrayPicture(width: small.x, height: small.y, pixels: bytes), cell: cell, seconds: seconds, focal: focal, center: center,
                    turn: turn)
                settle()
                done(pose)
            }
        }
        commands.commit()
    }

    /// Waits for the frames so far.
    func finish()
    {
        for _ in 0..<3
        {
            free.wait()
        }
        for _ in 0..<3
        {
            free.signal()
        }
    }
}
