import Testing

@testable import GossamerCapture

@Suite struct HeldTurnTests
{
    @Test func followsGravityOnceItIsSure()
    {
        var held = HeldTurn()
        #expect(held.quarters == 1, "upright at first")
        held.feel(x: -1, y: 0.1) // On its left side: just as the sensor lies
        #expect(held.quarters == 0)
        held.feel(x: -0.1, y: 0.1) // Flat on a table
        held.feel(x: -0.68, y: -0.72) // Between two
        #expect(held.quarters == 0)
        held.feel(x: 0.9, y: -0.2)
        #expect(held.quarters == 2)
        held.feel(x: 0, y: 1)
        #expect(held.quarters == 3)
        held.feel(x: 0.1, y: -0.7) // Tilted down
        #expect(held.quarters == 1)
    }
}
