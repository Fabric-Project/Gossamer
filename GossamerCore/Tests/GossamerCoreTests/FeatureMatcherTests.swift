import Metal
import Testing

@testable import GossamerCore

@Suite struct FeatureMatcherTests
{
    /// More features than fit into one table of similarities. The other way around they fit, and must give the same matches.
    @Test func matchesAcrossTables() throws
    {
        var generator = SeededGenerator(state: 11)
        let many = features(count: 5000, using: &generator)
        let copiedIndices = [0, 4095, 4096, 4999]
        let few = Features(copying: copiedIndices, of: many)

        let matcher = try FeatureMatcher(gpu: GPU(device: MTLCreateSystemDefaultDevice()!), features: [many, few])
        let matches = try matcher.match([(0, 1), (1, 0)])

        #expect(matches[0].map(\.a) == copiedIndices && matches[0].map(\.b) == [0, 1, 2, 3])
        #expect(matches[1].map(\.b) == copiedIndices && matches[1].map(\.a) == [0, 1, 2, 3])
    }

    /// Several batches of pairs that take turns with the same memory, against each pair alone
    @Test func matchesManyPairsLikeEachAlone() throws
    {
        var generator = SeededGenerator(state: 13)
        let original = features(count: 700, using: &generator)
        let photos = [700, 0, 40, 333, 1, 512, 90, 650, 200].map { count in
            Features(copying: Array((0..<700).shuffled(using: &generator).prefix(count)), of: original)
        }
        let pairs = photos.indices.flatMap { first in photos.indices.map { (first, $0) } }.filter { $0.0 != $0.1 }

        let matcher = try FeatureMatcher(gpu: GPU(device: MTLCreateSystemDefaultDevice()!), features: photos)
        let together = try matcher.match(pairs)

        #expect(pairs.count == 72 && together.count == pairs.count)
        for (pair, matches) in zip(pairs, together)
        {
            let alone = try matcher.match([pair])[0]
            #expect(matches.map(\.a) == alone.map(\.a) && matches.map(\.b) == alone.map(\.b), "\(pair)")
        }
        #expect(together.map(\.count).reduce(0, +) > 1000)
    }

    /// Seven photos that show the same things hold each other. The last two only share their later features, with each other.
    @Test func comparesAllFeaturesOnlyWherePhotosAreWeaklyHeld() throws
    {
        var generator = SeededGenerator(state: 14)
        let held = features(count: 600, using: &generator)
        let shared = features(count: 300, using: &generator)
        let lonely = (0..<2).map { _ in
            let own = features(count: 300, using: &generator)
            return Features(positions: own.positions + shared.positions, descriptors: own.descriptors + shared.descriptors)
        }
        let photos = Array(repeating: held, count: 7) + lonely
        let pairs = photos.indices.flatMap { first in (first + 1..<photos.count).map { (first, $0) } }
        let matcher = try FeatureMatcher(gpu: GPU(device: MTLCreateSystemDefaultDevice()!), features: photos)

        let all = try matcher.match(pairs)
        let some = try matcher.matchSparingly(pairs)

        for (pair, matches) in zip(pairs, zip(all, some))
        {
            let isHeld = pair.1 < 7
            #expect(matches.0.count == (isHeld ? 600 : pair.0 == 7 ? 300 : matches.0.count))
            #expect(matches.1.map(\.a) == matches.0.map(\.a).filter { !isHeld || $0 < 300 }, "\(pair)")
        }
    }

    /// Counts that don't fill the blocks the GPU works in, against comparing all with all
    @Test(arguments: [(1003, 530), (530, 1003), (37, 40), (9, 700), (64, 64), (1, 5)])
    func matchesWhatComparingEverythingFinds(counts: (Int, Int)) throws
    {
        var generator = SeededGenerator(state: 12)
        let first = features(count: counts.0, using: &generator)
        var second = features(count: counts.1, using: &generator)
        // Half look like one of the first photo, some more than others, and some twice
        for feature in 0..<counts.1 / 2
        {
            let original = Int.random(in: 0..<counts.0, using: &generator) * Features.descriptorSize
            for place in 0..<Features.descriptorSize
            {
                let value = Int(first.descriptors[original + place]) + Int.random(in: 0...feature % 60, using: &generator)
                second.descriptors[feature * Features.descriptorSize + place] = UInt8(min(value, 255))
            }
        }

        let matcher = try FeatureMatcher(gpu: GPU(device: MTLCreateSystemDefaultDevice()!), features: [first, second])
        let matches = try matcher.match([(0, 1)])[0]

        let expected = Self.mutualMatches(first, second)
        #expect(matches.map(\.a) == expected.map(\.0) && matches.map(\.b) == expected.map(\.1))
        #expect(counts.0 < 30 || expected.count > 5, "\(expected.count) matches are too few to tell")
    }

    private static func mutualMatches(_ first: Features, _ second: Features) -> [(Int, Int)]
    {
        let backwards = (0..<second.count).map { best(of: first, for: second, $0) }
        return (0..<first.count).compactMap { feature in
            guard let other = best(of: second, for: first, feature), backwards[other] == feature else
            {
                return nil
            }
            return (feature, other)
        }
    }

    /// The most similar one, if it is clearly more similar than the runner-up
    private static func best(of others: Features, for features: Features, _ feature: Int) -> Int?
    {
        let similarities = (0..<others.count).map { other in
            (0..<Features.descriptorSize).reduce(0) {
                $0 + Int(features.descriptors[feature * Features.descriptorSize + $1])
                    * Int(others.descriptors[other * Features.descriptorSize + $1])
            }
        }
        let order = similarities.indices.sorted { (similarities[$0], $1) > (similarities[$1], $0) }
        let record = SimilarityRecord(
            index: UInt32(order[0]), bestSimilarity: Float(similarities[order[0]]) / 262_144,
            secondSimilarity: order.count > 1 ? Float(similarities[order[1]]) / 262_144 : -1)
        return record.matchingAngle == nil ? nil : order[0]
    }

    /// Each has a few large values in random places, so that no two are alike.
    private func features(count: Int, using generator: inout SeededGenerator) -> Features
    {
        var descriptors = [UInt8](repeating: 0, count: count * Features.descriptorSize)
        for feature in 0..<count
        {
            for place in (0..<Features.descriptorSize).shuffled(using: &generator).prefix(16)
            {
                descriptors[feature * Features.descriptorSize + place] = 128
            }
        }
        return Features(positions: Array(repeating: .zero, count: count), descriptors: descriptors)
    }
}
