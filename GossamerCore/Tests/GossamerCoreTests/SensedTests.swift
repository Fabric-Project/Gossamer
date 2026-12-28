import CoreMedia
import Testing
import simd

@testable import GossamerCore

@Suite struct SensedTests
{
    private func turn(_ degrees: Float, _ axis: SIMD3<Float>) -> simd_float3x3
    {
        simd_float3x3(simd_quatf(angle: degrees * .pi / 180, axis: simd_normalize(axis)))
    }
    private func camera(_ turn: simd_float3x3, at place: SIMD3<Float>) -> Camera
    {
        let rows = turn.transpose
        return Camera(
            rotation: (rows[0], rows[1], rows[2]), translation: -(turn * place), focal: [800, 800], center: [480, 640], width: 960,
            height: 1280)
    }
    /// Frames of a phone that pans, and where the phone thinks north is
    private let north = simd_float3x3(simd_quatf(angle: 2, axis: simd_normalize([0.2, 1, -0.4])))
    private func path(_ i: Int) -> (turn: simd_float3x3, place: SIMD3<Float>)
    {
        (turn(Float(i) * 6, [0.1, 1, 0.05]), [Float(i) * 0.2, 0, 0])
    }
    private func sensed(_ count: Int) -> [Sensed?]
    {
        (0..<count).map { Sensed(movie: 0, seconds: Double($0) * 0.3, turn: path($0).turn * north) }
    }

    /// A phone that stands upright looks ahead, and what is up for it is up in the picture.
    @Test func picturesAreTurnedLikeThePhone()
    {
        #expect(
            Sensed.fromPhone(1) * SIMD3(0, 0, -1) == [0, 0, 1] && Sensed.fromPhone(1) * SIMD3(0, 1, 0) == [0, -1, 0]
                && Sensed.fromPhone(1) * SIMD3(1, 0, 0) == [1, 0, 0])
        // Turned another quarter clockwise, what was up in the picture is on its right.
        #expect(Sensed.fromPhone(2) * SIMD3(0, 1, 0) == [1, 0, 0] && Sensed.fromPhone(0) * SIMD3(0, 1, 0) == [-1, 0, 0])
    }

    @Test func findsTheAttitudeBetweenSamples() throws
    {
        func sample(_ time: Double, _ degrees: Float) -> MotionSample
        {
            .init(
                time: time, turning: .zero, acceleration: .zero, gravity: [0, 0, -1],
                attitude: simd_quatf(angle: degrees * .pi / 180, axis: [0, 0, 1]).vector)
        }
        let samples = [sample(1, 0), sample(1.01, 10), sample(1.02, 30)]
        #expect(abs(try #require(Sensed.attitude(samples, at: 1.015)).angle * 180 / .pi - 20) < 0.01)
        #expect(Sensed.attitude(samples, at: 2) == nil && Sensed.attitude([], at: 1) == nil)
    }

    @Test func knowsHowAPhotoIsTurnedFromItsNeighbors() throws
    {
        var cameras: [Camera?] = (0..<10).map { camera(path($0).turn, at: path($0).place) }
        cameras[4] = nil
        let guide = TurnGuide(sensed(10), cameras)
        #expect(TurnGuide.degrees(try #require(guide.turn(of: 4)), path(4).turn) < 0.1)
        #expect(try #require(guide.error(of: 5, camera(turn(40, [1, 0, 0]) * path(5).turn, at: .zero))) > 39)
        #expect(simd_distance(try #require(guide.down), north * SIMD3(0, 0, -1)) < 1e-3)
        // Without motion it knows nothing.
        #expect(TurnGuide([Sensed?](repeating: nil, count: 10), cameras).turn(of: 4) == nil)
    }

    @Test func correctsGuessedCameras()
    {
        var random = SeededRandom(state: 3)
        let guesses: [Camera?] = (0..<12).map { i in
            let off =
                i == 7
                ? turn(120, [0, 1, 0])
                : turn(4, [.random(in: -1...1, using: &random), .random(in: -1...1, using: &random), .random(in: -1...1, using: &random)])
            return camera(off * path(i).turn, at: path(i).place)
        }
        let better = TurnGuide(sensed(12), guesses).corrected(guesses)
        for i in 0..<12
        {
            #expect(
                TurnGuide.degrees(simd_float3x3(better[i]!.matrix), path(i).turn) < 2.5
                    && simd_distance(better[i]!.position, path(i).place) < 1e-3)
        }
        // If the guesses have nothing in common, it is not for the phone to say.
        let wild: [Camera?] = (0..<12).map { camera(turn(Float($0) * 77, [Float($0 % 3), 1, Float($0 % 5) - 2]), at: .zero) }
        #expect(zip(TurnGuide(sensed(12), wild).corrected(wild), wild).allSatisfy { $0!.translation == $1!.translation })
    }

    /// 15 good matches among 40 are too few to find a camera from nothing.
    @Test func placesAPhotoWithFewMatches() throws
    {
        var random = SeededRandom(state: 5)
        let real = camera(path(3).turn, at: path(3).place)
        let back = simd_float3x3(real.matrix).transpose
        var points: [SIMD3<Float>] = []
        var positions: [SIMD2<Float>] = []
        for i in 0..<40
        {
            let at = SIMD2<Float>(.random(in: 20...940, using: &random), .random(in: 20...1260, using: &random))
            let z = Float.random(in: 2...6, using: &random)
            points.append(back * (SIMD3((at - real.center) / real.focal, 1) * z) + real.position)
            positions.append(i < 15 ? at : [.random(in: 0...960, using: &random), .random(in: 0...1280, using: &random)])
        }
        #expect(CameraPlacement.place(real, points: points, positions: positions) == nil)
        let found = try #require(
            CameraPlacement.place(real, turned: turn(1, [1, 1, 0]) * path(3).turn, points: points, positions: positions))
        #expect(simd_distance(found.camera.position, real.position) < 0.02 && found.inliers.count >= 15)
        #expect(CameraPlacement.place(real, turned: turn(30, [1, 1, 0]) * path(3).turn, points: points, positions: positions) == nil)
    }

    @Test func depthHasColors() throws
    {
        let picture = DepthPicture(time: .zero, width: 3, height: 1, meters: [0.3, 4.5, .infinity])
        let image = try #require(picture.image())
        let bytes = [UInt8](try #require(image.dataProvider?.data) as Data)
        #expect(bytes[0] > bytes[2] && bytes[6] > bytes[4] && Array(bytes[8..<11]) == [0, 0, 0])
    }
}
