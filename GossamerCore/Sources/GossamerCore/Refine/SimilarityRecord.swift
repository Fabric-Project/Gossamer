import Foundation

/// What a feature is most similar to, as Matching.metal writes it. Similarities are cosines of the angle between descriptors.
struct SimilarityRecord
{
    /// In radians
    static let largestAngle: Float = 0.8
    /// The best angle must be smaller than this share of the runner-up's.
    static let largestAngleRatio: Float = 0.85

    var index: UInt32
    var bestSimilarity: Float
    var secondSimilarity: Float

    /// The angle to the most similar feature, or nil if it is too large or the runner-up is about as good.
    var matchingAngle: Float?
    {
        guard bestSimilarity > 0 else
        {
            return nil
        }
        let bestAngle = acos(min(bestSimilarity, 1))
        let secondAngle = acos(min(max(secondSimilarity, -1), 1))
        let isClear = bestAngle < Self.largestAngle && bestAngle < Self.largestAngleRatio * secondAngle
        return isClear ? bestAngle : nil
    }
}
