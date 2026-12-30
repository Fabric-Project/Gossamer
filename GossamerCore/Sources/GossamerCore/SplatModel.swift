import Foundation
import Metal
import simd

/// Every splat of a scene, in GPU buffers.
final class SplatModel
{
    /// Degree 1 to 3 spherical harmonics: 15 coefficients of RGB.
    static let restCount = 45

    var geometry, rest, motion: MTLBuffer
    var count: Int
    /// Where each 32 splats are, for the rasterizer, which finds out if this is nil. The optimizer keeps it right. Whoever else moves splats
    /// must forget it.
    var boxes: MTLBuffer?
    /// Whether any splat may move or fade
    let moves: Bool

    init(device: MTLDevice, geometry: [Float], rest: [Float]?, motion: [Motion]? = nil) throws
    {
        count = geometry.count / Splat.floatCount
        moves = motion != nil
        precondition(motion == nil || motion!.count == count)
        precondition(rest == nil || rest!.count == count * Self.restCount)
        guard let g = device.makeBuffer(length: max(geometry.count * 4, 4), options: .storageModeShared),
            let m = device.makeBuffer(length: max(count * Motion.floatCount * 4, 4), options: .storageModeShared),
            let r = device.makeBuffer(length: max(count * Self.restStride, 4), options: .storageModeShared)
        else
        {
            throw GossamerError.gpu("cannot allocate \(count) splats")
        }
        geometry.withUnsafeBytes { if $0.count > 0 { g.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        rest.map { Self.write($0, to: r) }
        let floats = m.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<count
        {
            for (k, value) in (motion?[i] ?? .still).floats.enumerated()
            {
                floats[i * Motion.floatCount + k] = value
            }
        }
        self.geometry = g
        self.rest = r
        self.motion = m
    }

    var paths: [Motion]
    {
        let floats = motion.contents().assumingMemoryBound(to: Float.self)
        return (0..<count).map { Motion(at: floats + $0 * Motion.floatCount) }
    }
}
