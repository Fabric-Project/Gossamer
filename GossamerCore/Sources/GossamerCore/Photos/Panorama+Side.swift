import CoreGraphics
import Foundation
import simd

extension Panorama
{
    enum Side: Int, CaseIterable, Sendable
    {
        case front, right, back, left, up, down

        /// From directions in the panorama (x right, y down, z to its middle) to those in this side's own camera
        var turn: simd_float3x3
        {
            let rows: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) =
                switch self
                {
                case .front: ([1, 0, 0], [0, 1, 0], [0, 0, 1])
                case .right: ([0, 0, -1], [0, 1, 0], [1, 0, 0])
                case .back: ([-1, 0, 0], [0, 1, 0], [0, 0, -1])
                case .left: ([0, 0, 1], [0, 1, 0], [-1, 0, 0])
                case .up: ([1, 0, 0], [0, 0, 1], [0, -1, 0])
                case .down: ([1, 0, 0], [0, 0, -1], [0, 1, 0])
                }
            return simd_float3x3(rows: [rows.0, rows.1, rows.2])
        }

        var name: String { "\(self)" }
    }
}
