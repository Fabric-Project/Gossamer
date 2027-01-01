import Testing
import simd

@testable import GossamerCore

@Suite struct StillPhonesTests
{
    @Test func phonesThatStoodStillNeedFewFrames()
    {
        let slots = CameraFinder.slots([false, true, false], moments: 20)
        func moments(_ camera: Int) -> [Int]
        {
            slots.filter { $0 % 3 == camera }.map { $0 / 3 }
        }
        #expect(moments(0) == Array(0..<20) && moments(2) == Array(0..<20))
        #expect(moments(1) == [2, 7, 12, 17])
        #expect(slots == slots.sorted())
    }

    /// As when all that moved were not by Gossamer Capture, or the part is short
    @Test func nothingIsAskedForTwice()
    {
        #expect(CameraFinder.slots([false, false], moments: 5) == Array(0..<10))
        #expect(CameraFinder.slots([true, true], moments: 2) == Array(0..<4))
    }

    @Test func standingPathIsInTheMiddleOfItsPlaces()
    {
        let places = [-0.01, 0.01].map { (x: Float) in
            CameraPath.Place(
                seconds: Double(x), turn: simd_quatf(angle: x, axis: [0, 1, 0]), position: [x, 2, 3], gain: [1 + x, 1, 1], shift: [x, 0])
        }
        let path = CameraPath(places).standing()
        for seconds in [-5.0, 0, 5]
        {
            let place = path.place(at: seconds)
            #expect(simd_distance(place.position, [0, 2, 3]) < 1e-6 && place.turn.angle < 1e-3)
            #expect(simd_distance(place.gain, .one) < 1e-6 && abs(place.shift.x) < 1e-6)
        }
        #expect(CameraPath([]).standing().places.isEmpty)
    }
}
