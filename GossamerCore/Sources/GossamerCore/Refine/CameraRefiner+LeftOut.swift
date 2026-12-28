import Foundation
import simd

extension CameraRefiner
{
    /// `details` counts those found per photo, `matches` those that look alike per pair.
    static func explain(_ leftOut: [Int], details: [Int], pairs: [(Int, Int)], matches: [Int]) -> [LeftOut]
    {
        guard !leftOut.isEmpty else
        {
            return []
        }
        let usual = details.sorted()[details.count / 2]
        let missing = Set(leftOut)
        return leftOut.map { photo in
            var placed = 0
            var others = 0 // The most in common with one photo of each kind
            for (pair, count) in zip(pairs, matches) where pair.0 == photo || pair.1 == photo
            {
                if missing.contains(pair.0 == photo ? pair.1 : pair.0)
                {
                    others = max(others, count)
                }
                else
                {
                    placed = max(placed, count)
                }
            }
            // Even photos of different places have a few details that look alike.
            let reason: LeftOut.Reason =
                details[photo] < max(100, usual / 8)
                ? .noDetail : max(placed, others) < 30 ? .noMatches : others > 2 * placed ? .onlyMatchesLeftOut : .unclear
            return LeftOut(photo: photo, reason: reason)
        }
    }
}
