import GossamerCore
import Metal
import Testing

@Suite struct PrimitivesTests
{
    let primitives = try! Primitives(device: MTLCreateSystemDefaultDevice()!)

    // Sizes straddle the block sizes and force one, two and three scan levels.
    @Test(arguments: [1, 31, 1024, 1025, 100_003, 1_500_000])
    func exclusiveSumMatchesCPU(count: Int) throws
    {
        var rng = SeededGenerator(state: 1)
        let values = (0..<count).map { _ in UInt32.random(in: 0..<100, using: &rng) }
        var total: UInt32 = 0
        let expected = values.map { value in
            defer { total += value }
            return total
        }
        #expect(try primitives.exclusiveSum(values) == expected)
    }

    @Test(arguments: [1, 33, 2048, 2049, 300_007])
    func sortOrdersFullWidthKeys(count: Int) throws
    {
        var rng = SeededGenerator(state: 2)
        let keys = (0..<count).map { _ in UInt32.random(in: 0...UInt32.max, using: &rng) }
        let order = keys.indices.sorted { (keys[$0], $0) < (keys[$1], $1) }
        let result = try primitives.sort(keys: keys, values: Array(0..<UInt32(count)), bits: 32)
        #expect(result.keys == order.map { keys[$0] })
        #expect(result.values == order.map { UInt32($0) })
    }

    @Test func sortKeepsEqualKeysInOrder() throws
    {
        var rng = SeededGenerator(state: 3)
        let keys = (0..<50_000).map { _ in UInt32.random(in: 0..<300, using: &rng) }
        let order = keys.indices.sorted { (keys[$0], $0) < (keys[$1], $1) }
        #expect(try primitives.sort(keys: keys, values: Array(0..<50_000), bits: 9).values == order.map { UInt32($0) })
    }
}
