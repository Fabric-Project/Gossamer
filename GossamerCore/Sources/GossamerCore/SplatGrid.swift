import Foundation
import simd

/// Cuts a splat into a grid of smaller ones.
struct SplatGrid
{
    private let splat: Splat
    /// Pieces along each axis
    private let count: SIMD3<Int>

    init(_ splat: Splat, split: SIMD3<UInt32>)
    {
        self.splat = splat
        count = SIMD3<Int>(truncatingIfNeeded: split.replacing(with: 1, where: split .== 0))
    }

    /// Only the pieces near probes that still lacked detail. There are 3 x 3 x 3 probes in a splat.
    func pieces(_ probes: UnsafeMutablePointer<DetailProbe>) -> [Splat]
    {
        let meanLoss = Self.meanLoss(probes)
        return (0..<Detail.cellCount).filter { Self.lacksDetail(probes[$0], meanLoss) }.flatMap(pieces(near:))
    }

    private static func meanLoss(_ probes: UnsafeMutablePointer<DetailProbe>) -> Float
    {
        var sum: Float = 0
        var count: Float = 0
        for cell in 0..<Detail.cellCount where probes[cell].seen > 0
        {
            sum += probes[cell].loss / Float(probes[cell].seen)
            count += 1
        }
        return sum / max(count, 1)
    }

    private static func lacksDetail(_ probe: DetailProbe, _ meanLoss: Float) -> Bool
    {
        let seen = Float(probe.seen)
        guard seen > 0, Float(probe.high) / seen > 0.6 else
        {
            return false
        }
        return meanLoss > 1e-12 ? probe.loss / seen / meanLoss >= 0.7 : true
    }

    private func pieces(near cell: Int) -> [Splat]
    {
        let columns = Self.indices(count.x, side: cell / 9)
        let rows = Self.indices(count.y, side: cell / 3 % 3)
        let layers = Self.indices(count.z, side: cell % 3)
        return columns.flatMap { x in rows.flatMap { y in layers.map { z in piece(SIMD3(Float(x), Float(y), Float(z))) } } }
    }

    /// The first half of the pieces belong to the probe on the low side, the last half to the high side.
    private static func indices(_ count: Int, side: Int) -> Range<Int>
    {
        let half = count / 2
        return [0..<half, half..<half + count % 2, half + count % 2..<count][side]
    }

    private func piece(_ index: SIMD3<Float>) -> Splat
    {
        let counts = SIMD3<Float>(count)
        let spacing = Float(12).squareRoot() * simd.exp(splat.logScale) / counts
        let first = (counts - 1) / 2
        var piece = splat
        piece.logScale = splat.logScale - simd.log(counts)
        piece.position = splat.position + splat.axes * ((index - first) * spacing)
        return piece
    }
}
