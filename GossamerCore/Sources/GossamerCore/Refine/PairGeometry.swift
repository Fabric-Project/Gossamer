import Foundation
import GossamerTracking
import simd

/// Keeps the matches between two photos that fit one relative camera motion.
///
/// The approximate cameras already say roughly on which line of the other photo a feature must lie. Correcting that motion
/// while the allowed distance to the line shrinks separates true matches from false ones.
enum PairGeometry
{
    private static let distances: [Double] = [32, 16, 8, 4, 3]

    /// Indices of the matches to keep. Positions are in pixels.
    static func inliers(_ a: [SIMD2<Float>], _ b: [SIMD2<Float>], from: Camera, to: Camera) -> [Int]
    {
        guard a.count >= 12, var motion = PairMotion(from: from, to: to) else
        {
            return []
        }
        let matches = PairMatches(a, b, from: from, to: to)
        for distance in distances
        {
            for _ in 0..<4
            {
                guard let better = matches.improve(motion, within: distance) else
                {
                    return []
                }
                motion = better
            }
        }
        let last = distances.last!
        let lines = PairLines(motion)
        let kept = matches.indices.filter { abs(matches.error(lines, $0)) < last }
        return kept.count >= 15 && kept.count * 4 > matches.indices.count ? kept : []
    }
}
