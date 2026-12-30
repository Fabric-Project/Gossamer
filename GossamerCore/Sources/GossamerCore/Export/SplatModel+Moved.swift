import Foundation
import Metal
import simd

extension SplatModel
{
    /// A copy in another space, with everything that depends on it: places, sizes, turns, shine and speeds
    func moved(by placement: Placement, device: MTLDevice) throws -> SplatModel
    {
        let turn = HarmonicTurn(placement.turn)
        let copy = try SplatModel(
            device: device, geometry: geometry.array(of: Float.self, count: count * Splat.floatCount), rest: harmonics(turnedBy: turn), motion: paths)
        nonisolated(unsafe) let splats = copy.geometry.contents().assumingMemoryBound(to: Float.self)
        nonisolated(unsafe) let motions = copy.motion.contents().assumingMemoryBound(to: Float.self)
        let growth = Float(log(placement.scale))
        concurrentChunks(count) { chunk in
            for index in chunk
            {
                var splat = Splat(at: splats + index * Splat.floatCount)
                let old = simd_quatd(
                    ix: Double(splat.rotation.y), iy: Double(splat.rotation.z), iz: Double(splat.rotation.w), r: Double(splat.rotation.x))
                let new = simd_quatf(vector: SIMD4<Float>((placement.turn * old.normalized).vector))
                splat.position = SIMD3<Float>(placement.applied(to: SIMD3<Double>(splat.position)))
                splat.logScale += growth
                splat.rotation = [new.real, new.imag.x, new.imag.y, new.imag.z]
                splat.write(to: splats + index * Splat.floatCount)
                let velocity = motions + index * Motion.floatCount
                let speed = placement.scale * placement.turn.act(SIMD3(Double(velocity[0]), Double(velocity[1]), Double(velocity[2])))
                for axis in 0..<3
                {
                    velocity[axis] = Float(speed[axis])
                }
            }
        }
        return copy
    }

    private func harmonics(turnedBy turn: HarmonicTurn) -> [Float]
    {
        var result = harmonics(0..<count)
        result.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let floats = buffer
            concurrentChunks(count) { chunk in
                for index in chunk
                {
                    turn.apply(to: floats.baseAddress! + index * Self.restCount)
                }
            }
        }
        return result
    }
}
