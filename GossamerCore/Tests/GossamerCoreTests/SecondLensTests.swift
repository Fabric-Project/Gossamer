import Testing
import simd

@testable import GossamerCore

@Suite struct SecondLensTests
{
    private static let size = (width: 1600, height: 900)

    private static func camera(_ rotation: simd_double3x3, _ position: SIMD3<Double>, focal: Float) -> Camera
    {
        let rows = rotation.transpose
        return Camera(
            rotation: (SIMD3<Float>(rows[0]), SIMD3<Float>(rows[1]), SIMD3<Float>(rows[2])), translation: SIMD3<Float>(-(rotation * position)),
            focal: [focal, focal], center: [800, 450], width: size.width, height: size.height)
    }

    private static func turned(_ degrees: Double) -> simd_double3x3
    {
        simd_double3x3(simd_quatd(angle: degrees * .pi / 180, axis: [0, 1, 0]))
    }

    /// Each place as these cameras see it, with a descriptor of its own. What a camera doesn't see has no match.
    private static func features(_ places: [SIMD3<Double>], _ lenses: [FixedCameraRefiner.Lens]) -> (all: [Features], indices: [[Int?]])
    {
        var random = SeededRandom(state: 4)
        var all = [Features](repeating: Features(), count: lenses.count)
        var indices = [[Int?]](repeating: [], count: lenses.count)
        for place in places
        {
            let descriptor = (0..<128).map { _ in Float.random(in: 0...1, using: &random) }
            let length = descriptor.reduce(0) { $0 + $1 * $1 }.squareRoot()
            for (k, lens) in lenses.enumerated()
            {
                guard let at = lens.project(place), at.x > 0, at.y > 0, at.x < Double(size.width), at.y < Double(size.height) else
                {
                    indices[k].append(nil)
                    continue
                }
                indices[k].append(all[k].count)
                all[k].positions.append(SIMD2<Float>(at) + SIMD2(.random(in: -0.3...0.3, using: &random), .random(in: -0.3...0.3, using: &random)))
                all[k].descriptors += descriptor.map { UInt8(min($0 / length * 512, 255)) }
            }
        }
        return (all, indices)
    }

    /// Two phones see the same places. The second lens of the first one shows twice as much, sits 2 cm beside the first, and is turned a little from
    /// where the phone says it is.
    @Test func placesSecondLensWhereThePhoneSaysAndCorrectsIt() throws
    {
        var random = SeededRandom(state: 5)
        let places = (0..<900).map { _ in
            SIMD3<Double>(.random(in: -0.7...0.7, using: &random), .random(in: -0.4...0.4, using: &random), .random(in: 1...1.8, using: &random))
        }
        let bend = Distortion(k1: 0.03, k2: -0.02)
        let first = Self.camera(Self.turned(0), .zero, focal: 1100)
        let other = Self.camera(Self.turned(-30), [-1, 0, 0.2], focal: 1100)
        let shift = SIMD3(0.02, 0, 0)
        let truth = Self.camera(Self.turned(0.4), -(Self.turned(0.4).transpose * shift * 0.4), focal: 606)
        let lenses = [(first, Distortion()), (other, Distortion()), (truth, bend)].map { FixedCameraRefiner.Lens($0, $1) }
        let (all, indices) = Self.features(places, lenses)
        let matches = zip(indices[0], indices[1]).compactMap { a, b in a.flatMap { a in b.map { FixedCameraRefiner.Match(moment: 0, a: a, b: $0) } } }
        let found = FixedCameraRefiner.Result(
            cameras: [first, other], distortions: [Distortion(), Distortion()], pairs: [(0, 1)], matches: [matches])
        let second = FixedCameraRefiner.SecondLens(
            first: 0, offset: LensOffset(turn: matrix_identity_double3x3, shift: shift), camera: Self.camera(Self.turned(0), .zero, focal: 600),
            features: [all[2]])

        let placed = try #require(try FixedCameraRefiner.SecondLensPlacer(found, features: [Array(all[0..<2])]).place(second))

        #expect(acos(min(simd_dot(placed.camera.rotation.2, truth.rotation.2), 1)) < 0.001)
        #expect(simd_distance(placed.camera.position, truth.position) < 0.005)
        #expect(abs(placed.camera.focal.x / truth.focal.x - 1) < 0.005)
        #expect(placed.seen.count * 10 > matches.count * 9)
        #expect(placed.seen.allSatisfy { point, feature in indices[0].firstIndex(of: point.views[0].feature) == indices[2].firstIndex(of: feature) })

        var result = found
        result.add(placed.camera, placed.distortion, placed.seen)
        #expect(result.cameras.count == 3 && result.pairs.map(\.1) == [1, 2, 2])
        #expect(result.matches[1].count == placed.seen.count && result.matches[2].count == placed.seen.count)
    }

    @Test func lensThatSharesTooLittleIsLeftOut() throws
    {
        let camera = Self.camera(Self.turned(0), .zero, focal: 1100)
        let found = FixedCameraRefiner.Result(
            cameras: [camera, camera], distortions: [Distortion(), Distortion()], pairs: [(0, 1)], matches: [[]])
        let second = FixedCameraRefiner.SecondLens(
            first: 0, offset: LensOffset(turn: matrix_identity_double3x3, shift: .zero), camera: camera, features: [Features()])
        #expect(try FixedCameraRefiner.SecondLensPlacer(found, features: [[Features(), Features()]]).place(second) == nil)
    }

    /// The phone gives the offset in the axes of stored pictures, which lie on their side when it stands.
    @Test func offsetTurnsWithThePicture() throws
    {
        let told: [Float] = [1, 0, 0, 20, 0, 1, 0, 5, 0, 0, 1, 1]
        let lying = try #require(LensOffset(fromFirst: told, quarterTurns: 0))
        let standing = try #require(LensOffset(fromFirst: told, quarterTurns: 1))
        #expect(simd_distance(lying.shift, [0.02, 0.005, 0.001]) < 1e-6)
        // A quarter clockwise takes what was on the right to the bottom, and what was at the bottom to the left.
        #expect(simd_distance(standing.shift, [-0.005, 0.02, 0.001]) < 1e-6)
        #expect(LensOffset(fromFirst: nil, quarterTurns: 0) == nil)
    }

    /// The floor alone says little about the focal length, so what the phone says has to hold against a wrong guess.
    @Test func toldFocalLengthReplacesTheGuess()
    {
        let guesses = [0.0, 40, 80].map { Self.camera(Self.turned($0), SIMD3($0 / 80, 0, 0), focal: 1000) }
        let guess = FixedCameraRefiner.Guess(guesses, focals: [1200, nil, 1210])
        var changes = [Double](repeating: 0, count: guess.shared + FixedCameraRefiner.Guess.common)
        changes[guess.shared] = 0.05
        let lenses = guess.lenses(changes)
        #expect(lenses[0].focal.x == 1200 && lenses[2].focal.x == 1210)
        // The guess for the one in between was off by as much as for the others.
        #expect(abs(lenses[1].focal.x / exp(0.05) - 1210) < 1)
    }

    @Test func gridFindsAllThatAreNear()
    {
        var random = SeededRandom(state: 6)
        let positions = (0..<500).map { _ in SIMD2<Float>(.random(in: 0...1600, using: &random), .random(in: 0...900, using: &random)) }
        let grid = FeatureGrid(positions, width: Self.size.width, height: Self.size.height)
        for place in [SIMD2<Float>(5, 5), [800, 450], [1599, 899], [-20, 300], [5000, 5000]]
        {
            var found = Set<Int>()
            grid.near(place, 70) { found.insert($0) }
            #expect(found == Set(positions.indices.filter { simd_distance(positions[$0], place) < 70 }))
        }
    }
}
