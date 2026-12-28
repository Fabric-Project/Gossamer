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

private extension Features
{
    init(copying indices: [Int], of other: Features)
    {
        let size = Self.descriptorSize
        let descriptors = indices.flatMap { other.descriptors[$0 * size..<($0 + 1) * size] }
        self.init(positions: indices.map { other.positions[$0] }, descriptors: descriptors)
    }
}
