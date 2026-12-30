import Testing
import simd

@testable import GossamerCore

@Suite struct MortonOrderTests
{
    /// More than one core's share, with many in the same place, which must stay in order.
    @Test(arguments: [0, 1, 5, 4097, 60_000])
    func isTheOrderOfTheCodes(count: Int)
    {
        var random = SeededGenerator(state: 5)
        let positions = (0..<count).map { _ in SIMD3<Float>(SIMD3<Int32>.random(in: 0..<24, using: &random)) }
        let codes = mortonCodes(positions)
        let expected = codes.indices.sorted { (codes[$0], $0) < (codes[$1], $1) }
        #expect(mortonOrder(positions) == expected)
    }

    @Test func interleavesTheBitsOfTheAxes()
    {
        let last = Float((1 << 21) - 1)
        let codes = mortonCodes([.zero, [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 0, 0], SIMD3(repeating: last)])
        #expect(codes == [0, 1, 2, 4, 9, (1 << 63) - 1])
    }
}
