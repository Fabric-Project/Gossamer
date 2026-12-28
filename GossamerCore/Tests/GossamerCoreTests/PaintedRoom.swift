import Foundation
import simd

@testable import GossamerCore

/// A room whose walls are covered in random shapes, for photos of any kind whose cameras are known exactly.
struct PaintedRoom: Sendable
{
    private static let half = SIMD3<Float>(4, 2.5, 5)
    private static let side = 1024

    /// Six walls, one after another
    private let paint: [SIMD3<Float>]

    init(state: UInt64 = 21)
    {
        var random = SeededGenerator(state: state)
        var paint = [SIMD3<Float>](repeating: SIMD3(repeating: 128), count: 6 * Self.side * Self.side)
        for wall in 0..<6
        {
            for size in [120, 60, 30, 15, 8]
            {
                for _ in 0..<150_000 / (size * size) + 40
                {
                    Self.addShape(to: &paint, wall, size: size, using: &random)
                }
            }
        }
        self.paint = paint
    }

    private static func addShape(to paint: inout [SIMD3<Float>], _ wall: Int, size: Int, using random: inout SeededGenerator)
    {
        let color = SIMD3<Float>.random(in: 10...245, using: &random)
        let middle = SIMD2(Int.random(in: 0..<side, using: &random), Int.random(in: 0..<side, using: &random))
        let reach = SIMD2(Int.random(in: size / 3...size, using: &random), Int.random(in: size / 3...size, using: &random))
        let isRound = Bool.random(using: &random)
        for y in max(middle.y - reach.y, 0)..<min(middle.y + reach.y, side)
        {
            for x in max(middle.x - reach.x, 0)..<min(middle.x + reach.x, side)
            {
                let place = SIMD2(Float(x - middle.x) / Float(reach.x), Float(y - middle.y) / Float(reach.y))
                if !isRound || simd_length_squared(place) < 1
                {
                    paint[(wall * side + y) * side + x] = color
                }
            }
        }
    }

    /// What is seen from `position` in `direction`
    private func color(_ position: SIMD3<Float>, _ direction: SIMD3<Float>) -> SIMD3<Float>
    {
        var nearest = Float.infinity
        var axis = 0
        for k in 0..<3 where abs(direction[k]) > 1e-9
        {
            let distance = ((direction[k] > 0 ? Self.half[k] : -Self.half[k]) - position[k]) / direction[k]
            if distance < nearest
            {
                nearest = distance
                axis = k
            }
        }
        let hit = (position + nearest * direction) / Self.half
        let place = (SIMD2(hit[(axis + 1) % 3], hit[(axis + 2) % 3]) + 1) / 2 * Float(Self.side) - 0.5
        return smooth(place, wall: axis * 2 + (direction[axis] > 0 ? 1 : 0))
    }

    private func smooth(_ place: SIMD2<Float>, wall: Int) -> SIMD3<Float>
    {
        let low = place.rounded(.down)
        let share = place - low
        func value(_ x: Float, _ y: Float) -> SIMD3<Float>
        {
            let x = min(max(Int(x), 0), Self.side - 1)
            let y = min(max(Int(y), 0), Self.side - 1)
            return paint[(wall * Self.side + y) * Self.side + x]
        }
        let top = simd_mix(value(low.x, low.y), value(low.x + 1, low.y), SIMD3(repeating: share.x))
        let bottom = simd_mix(value(low.x, low.y + 1), value(low.x + 1, low.y + 1), SIMD3(repeating: share.x))
        return simd_mix(top, bottom, SIMD3(repeating: share.y))
    }

    /// A photo by `camera`. `bend` turns a pixel's direction into where it really looks, both as seen from the camera, or nil for black.
    func photo(_ camera: Camera, bend: @Sendable (SIMD3<Float>) -> SIMD3<Float>? = { $0 }) throws -> Photo
    {
        let toWorld = camera.matrix.transpose
        let origin = SIMD3<Float>(camera.position)
        let turn = simd_float3x3(SIMD3<Float>(toWorld[0]), SIMD3<Float>(toWorld[1]), SIMD3<Float>(toWorld[2]))
        let rows = try concurrentMap(camera.height) { y in
            (0..<camera.width).flatMap { x -> [UInt8] in
                var sum = SIMD3<Float>.zero
                for k in 0..<4
                {
                    let pixel = SIMD2(Float(x) + (k % 2 == 0 ? 0.25 : 0.75), Float(y) + (k < 2 ? 0.25 : 0.75))
                    if let direction = bend(SIMD3((pixel - camera.center) / camera.focal, 1))
                    {
                        sum += color(origin, turn * direction)
                    }
                }
                let mean = sum / 4 + 0.5
                return [UInt8(mean.x), UInt8(mean.y), UInt8(mean.z), 255]
            }
        }
        return Photo(width: camera.width, height: camera.height, rgba: rows.flatMap { $0 })
    }
}
