import CoreImage
import CoreMedia
import Foundation
import Metal
import Testing
import simd

@testable import GossamerCapture
@testable import GossamerCore

@Suite struct LidarTests
{
    private let camera = Camera(
        rotation: ([1, 0, 0], [0, 1, 0], [0, 0, 1]), translation: .zero, focal: [1500, 1500], center: [960, 540], width: 1920, height: 1080)
    private func picture(_ meters: (Int, Int) -> Float) -> DepthPicture
    {
        DepthPicture(time: .zero, width: 320, height: 180, meters: (0..<320 * 180).map { meters($0 % 320, $0 / 320) })
    }

    @Test func leavesOutEdgesAndWhatIsFar() throws
    {
        let map = try #require(
            Lidar.map(
                picture { x, _ in x < 100 ? 1 : x < 200 ? 2 : 6 }, .init(photo: 0, camera: camera, distortion: Distortion()), ideal: camera)
        )
        let row = (0..<320).map { map.values[90 * 320 + $0] }
        #expect(
            row[1..<99].allSatisfy { $0 == 1 } && row[101..<199].allSatisfy { $0 == 2 }
                && [0, 99, 100, 199, 200, 300].allSatisfy { row[$0] == .infinity })
        // A picture of another shape shows something else.
        #expect(
            Lidar.map(
                DepthPicture(time: .zero, width: 320, height: 240, meters: .init(repeating: 1, count: 320 * 240)),
                .init(photo: 0, camera: camera, distortion: Distortion()), ideal: camera) == nil)
    }

    @Test func mostFramesAreWide()
    {
        #expect(
            Movie.split(80, [.wide, .telephoto]) == [60, 20] && Movie.split(81, [.wide, .telephoto]) == [61, 20]
                && Movie.split(2, [.wide, .telephoto]) == [2, 0])
        #expect(Movie.split(9, [.telephoto]) == [9] && Movie.split(80, [.wide, .ultraWide]) == [40, 40])
    }

    /// The parts of a map that points are in front of are wrong. Points behind it are hidden.
    @Test func leavesOutWhatIsBehindPoints() throws
    {
        var random = SeededRandom(state: 2)
        func points(_ z: Float, _ x: ClosedRange<Float>) -> [SIMD3<Float>]
        {
            (0..<200).map { _ in SIMD3(.random(in: x, using: &random) * z, .random(in: -0.35...0.35, using: &random) * z, z) }
        }
        let small = camera.resized(width: 320, height: 180)
        let map = DepthMap(camera: small, values: .init(repeating: 2, count: 320 * 180))
        // On the left LiDAR is right, on the right it is too far. More is hidden behind it on the left.
        let lidar = try #require(
            try Lidar(
                [0: map], points: points(2, -0.6 ... -0.05) + points(2, -0.6 ... -0.05) + points(1, 0.1...0.6) + points(4, -0.6 ... -0.05)))
        let row = lidar.maps[0]!.values[(90 * 320)..<(91 * 320)]
        #expect(row.prefix(110).allSatisfy { abs($0 - 2) < 0.05 } && row.suffix(110).allSatisfy { $0 == .infinity })
    }

    /// Straight lines bend in the video as in the depth, but not in the map.
    @Test func undoesTheLens() throws
    {
        let bend = Distortion(k1: -0.1)
        let ideal = bend.corrected(camera)
        /// A wall that is nearer on the right, as the bent picture shows it
        func wall(_ ray: SIMD2<Float>) -> Float
        {
            2 / (1 + 0.5 * ray.x)
        }
        let map = try #require(
            Lidar.map(
                picture { x, y in wall(bend.undo((SIMD2(Float(x) + 0.5, Float(y) + 0.5) * 6 - camera.center) / camera.focal)) },
                .init(photo: 0, camera: camera, distortion: bend), ideal: ideal))
        for (x, y) in [(10, 10), (300, 170), (160, 90), (40, 150)]
        {
            let ray = (SIMD2(Float(x) + 0.5, Float(y) + 0.5) - map.camera.center) / map.camera.focal
            #expect(abs(map.values[y * 320 + x] / wall(ray) - 1) < 0.003)
        }
    }

    @Test func leavesOutMapsThatContradictTheOthers() throws
    {
        var random = SeededRandom(state: 1)
        let points = (0..<400).map { _ in SIMD3<Float>(.random(in: -1...1, using: &random), .random(in: -0.5...0.5, using: &random), 5) }
        let small = camera.resized(width: 320, height: 180)
        func map(_ z: Float) -> DepthMap
        {
            DepthMap(camera: small, values: .init(repeating: z, count: 320 * 180))
        }
        let lidar = try #require(try Lidar([0: map(2), 1: map(2.02), 2: map(3), 3: map(1.99)], points: points))
        #expect(
            abs(lidar.scale - 2.5) < 0.05 && lidar.maps.keys.sorted() == [0, 1, 3] && lidar.contradicting == 1
                && abs(lidar.maps[0]!.values[500] - 5) < 0.1)
        #expect(try Lidar([0: map(2)], points: []) == nil)
    }

    @Test func thinsPointsToTheLimit() throws
    {
        let small = camera.resized(width: 320, height: 180)
        let device = MTLCreateSystemDefaultDevice()!
        let points = (0..<400).map { SIMD3<Float>(Float($0 % 20) / 10 - 1, Float($0 / 20) / 20 - 0.5, 5) }
        let lidar = try #require(try Lidar([0: DepthMap(camera: small, values: .init(repeating: 2, count: 320 * 180))], points: points))
        let picture = PixelImage(pixels: device.makeBuffer(length: 640 * 360 * 4)!, width: 640, height: 360)
        #expect(lidar.points([0: picture], limit: 1000).count <= 1000 && lidar.points([0: picture], limit: 1000).count > 400)
        #expect(lidar.points([0: picture], limit: 1_000_000).allSatisfy { abs($0.position.z - 5) < 0.1 })
    }

    /// In 20 pictures of a room, somebody walks by.
    @Test func whoeverMovesIsNotStill() throws
    {
        let still = try #require(
            Lidar.still((0..<20).map { k in picture { x, _ in x / 40 == k % 8 ? 1 : x == 319 && k > 3 ? .infinity : 3 } }))
        #expect(still.meters.enumerated().allSatisfy { i, z in i % 320 == 319 ? z == .infinity : z == 3 })
    }

    /// The network sees a box 10% too close, in front of a wall 5% too far away. LiDAR saw the left half of both, and the picture's lower half doesn't count.
    @Test func groundsDepthOnWhatWasMeasured()
    {
        let camera = camera.resized(width: 640, height: 360)
        let small = camera.resized(width: 320, height: 180)
        func isBox(_ x: Int, _ y: Int) -> Bool
        {
            (200..<440).contains(x) && (60..<300).contains(y)
        }
        var map = DepthMap(camera: camera, values: (0..<640 * 360).map { isBox($0 % 640, $0 / 640) ? 1.8 : 4.2 })
        map.ground(
            on: DepthMap(
                camera: small, values: (0..<320 * 180).map { $0 % 320 < 160 ? isBox($0 % 320 * 2, $0 / 320 * 2) ? 2 : 4 : .infinity })
        ) { $0.y < 0.5 }
        func at(_ x: Int, _ y: Int) -> Float
        {
            map.values[y * 640 + x]
        }
        // Both sides of the edge, and what lies close to what was measured
        #expect(abs(at(199, 100) - 4) < 0.03 && abs(at(200, 100) - 2) < 0.03 && abs(at(340, 100) - 2) < 0.03)
        // Too far from it, and what doesn't count
        #expect(abs(at(630, 100) - 4.2) < 0.01 && at(210, 200) == 1.8)
    }
}
