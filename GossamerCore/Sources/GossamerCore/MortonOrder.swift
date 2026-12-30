import Foundation
import simd

/// Indices along a space-filling curve, so that splats close in space are close in memory.
func mortonOrder(_ positions: [SIMD3<Float>]) -> [Int]
{
    RadixOrder(codes: mortonCodes(positions)).sorted()
}

/// Where each position is along the curve. The bits of its 3 coordinates take turns, 21 of each.
func mortonCodes(_ positions: [SIMD3<Float>]) -> [UInt64]
{
    let low = positions.reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }
    let high = positions.reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }
    let scale = Float((1 << 21) - 1) / simd_max(high - low, SIMD3(repeating: 1e-20))
    return [UInt64](unsafeUninitializedCapacity: positions.count) { buffer, count in
        nonisolated(unsafe) let codes = buffer
        concurrentChunks(positions.count) { range in
            for index in range
            {
                let cell = (positions[index] - low) * scale
                codes[index] = spreadBits(UInt64(cell.x)) | spreadBits(UInt64(cell.y)) << 1 | spreadBits(UInt64(cell.z)) << 2
            }
        }
        count = positions.count
    }
}

/// Puts two zero bits after each of the 21 low bits.
private func spreadBits(_ value: UInt64) -> UInt64
{
    var bits = value
    bits = (bits | bits << 32) & 0x1f00000000ffff
    bits = (bits | bits << 16) & 0x1f0000ff0000ff
    bits = (bits | bits << 8) & 0x100f00f00f00f00f
    bits = (bits | bits << 4) & 0x10c30c30c30c30c3
    return (bits | bits << 2) & 0x1249249249249249
}
