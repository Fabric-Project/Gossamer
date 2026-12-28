import Foundation
import Metal
import simd

/// Every splat of a scene, in GPU buffers.
final class SplatModel
{
    /// Degree 1 to 3 spherical harmonics: 15 coefficients of RGB.
    static let restCount = 45

    var geometry, rest: MTLBuffer
    var count: Int

    init(device: MTLDevice, geometry: [Float], rest: [Float]?) throws
    {
        count = geometry.count / Splat.floatCount
        precondition(rest == nil || rest!.count == count * Self.restCount)
        guard let g = device.makeBuffer(length: max(geometry.count * 4, 4), options: .storageModeShared),
            let r = device.makeBuffer(length: max(count * Self.restCount * 4, 4), options: .storageModeShared)
        else
        {
            throw GossamerError.gpu("cannot allocate \(count) splats")
        }
        geometry.withUnsafeBytes { if $0.count > 0 { g.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        rest?.withUnsafeBytes { if $0.count > 0 { r.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        self.geometry = g
        self.rest = r
    }
}
