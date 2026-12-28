import Metal
import Testing

@testable import GossamerCore

extension Features
{
    init(copying indices: [Int], of other: Features)
    {
        let size = Self.descriptorSize
        let descriptors = indices.flatMap { other.descriptors[$0 * size..<($0 + 1) * size] }
        self.init(positions: indices.map { other.positions[$0] }, descriptors: descriptors)
    }
}
