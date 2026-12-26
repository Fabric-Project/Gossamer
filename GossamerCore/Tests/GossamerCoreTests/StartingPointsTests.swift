import Foundation
import Metal
import Testing
import simd
@testable import GossamerCore

/// What a moving splat starts from.
@Suite struct StartingPointsTests {
    private let device = MTLCreateSystemDefaultDevice()!

    private func camera(_ degrees: Float) -> Camera {
        let a = degrees * .pi / 180, from = SIMD3<Float>(4 * sin(a), -1.5, -4 * cos(a)), z = simd_normalize(SIMD3(0, -1, 0) - from)
        let x = simd_normalize(simd_cross([0, 1, 0], z)), y = simd_cross(z, x)
        return Camera(rotation: (x, y, z), translation: -SIMD3(simd_dot(x, from), simd_dot(y, from), simd_dot(z, from)), focal: [300, 300], center: [240, 135], width: 480, height: 270)
    }

    private func picture(_ color: (Int, Int) -> SIMD4<UInt8>) -> PixelImage {
        let pixels = (0..<270).flatMap { y in (0..<480).map { color($0, y) } }
        return PixelImage(pixels: device.makeBuffer(bytes: pixels, length: pixels.count * 4)!, width: 480, height: 270)
    }

    @Test func silhouetteIgnoresNoiseAndSpecks() {
        let room = picture { x, y in SIMD4(repeating: UInt8(100 + (x + y) % 8)) }
        let now = picture { x, y in
            if (200..<260).contains(x), (100..<180).contains(y), !(225..<230).contains(x) { return SIMD4(20, 180, 60, 255) } // With a gap to close
            return x == 50 && y == 50 ? SIMD4(repeating: 255) : SIMD4(repeating: UInt8(100 + (x * 3 + y) % 8))
        }
        let mask = VisualHull.Silhouette(now, room: room).mask
        #expect(mask[140 * 480 + 227] == 1 && mask[140 * 480 + 210] == 1)
        #expect(mask[50 * 480 + 50] == 0 && mask[20 * 480 + 400] == 0)
        #expect((60 * 80..<72 * 92).contains(mask.count { $0 == 1 }))
    }

    @Test func silhouetteOfPeopleIsWhereTheyAre() throws {
        // They look just like the room, which hid them before.
        let room = picture { x, y in SIMD4(repeating: UInt8(100 + (x + y) % 8)) }
        #expect(!VisualHull.Silhouette(room, room: room).mask.contains(1))
        var people = [UInt8](repeating: 0, count: 480 * 270)
        for y in 100..<180 { for x in 200..<260 { people[y * 480 + x] = 1 } }
        let found = VisualHull.Silhouette(room, room: room, people: people)
        #expect(found.mask.count { $0 == 1 } == 64 * 84 && found.core.count { $0 == 1 } == 56 * 76)
        #expect(try People(gpu: GPU(device: device)).masks([(room.pixels, 480, 270)]) == [nil])
    }

    @Test func peopleAreLookedForInAllOfThePicture() {
        let wide = People.views(1920, 1080), tall = People.views(1080, 1920)
        #expect(wide.count == 3 && wide[0].minX == 0 && abs(wide[2].maxX - 1) < 1e-9 && wide[1].minX < wide[0].maxX && wide.allSatisfy { $0.height == 1 && $0.width == 0.5625 })
        #expect(tall.count == 3 && tall.allSatisfy { $0.width == 1 && $0.height == 0.5625 })
        #expect(People.views(800, 800) == [CGRect(x: 0, y: 0, width: 1, height: 1)])
        // Two views found the first person, and another stands close.
        let first = CGRect(x: 0.2, y: 0.1, width: 0.2, height: 0.8), again = CGRect(x: 0.21, y: 0.1, width: 0.2, height: 0.8), other = CGRect(x: 0.3, y: 0.1, width: 0.2, height: 0.8)
        #expect(People.distinct([(again, 0.5), (first, 0.9), (other, 0.4)]) == [first, other])
    }

    /// Somebody stands at one place in 7 of 10 frames, and at another in all of them.
    @Test func peopleWhoStayAreNotPartOfTheRoom() {
        let frames = (0..<10).map { k in picture { x, _ in SIMD4(repeating: x < 100 && k < 7 || x >= 400 ? 200 : UInt8(48 + k % 5)) }.pixels }
        let masks = (0..<10).map { k -> [UInt8]? in (0..<270 * 480).map { i in i % 480 < 100 && k < 7 || i % 480 >= 400 ? 1 : 0 } }
        let hidden = People.remove(masks, from: frames), room = device.makeBuffer(length: frames[0].length)!
        MovieSet.median(frames, into: room)
        let colors = room.array(of: SIMD4<UInt8>.self, count: 480 * 270)
        #expect(colors.indices.allSatisfy { i in i % 480 < 400 ? (48...52).contains(colors[i].x) && hidden[i] == 0 : colors[i].x == 200 && hidden[i] == 1 })
    }

    /// A ball in front of four cameras. What they see it in front of is a bit larger than the ball.
    @Test func hullIsWhereAllSeeSomebody() {
        let cameras = [-75, -25, 25, 75].map { camera(Float($0)) }, center = SIMD3<Float>(0.2, -1, 0.1), radius: Float = 0.5
        let room = picture { _, _ in SIMD4(repeating: 40) }
        let views = cameras.map { c in
            VisualHull.Silhouette(picture { x, y in
                let d = SIMD3((SIMD2(Float(x), Float(y)) + 0.5 - c.center) / c.focal, 1), ray = simd_normalize(c.rotation.0 * d.x + c.rotation.1 * d.y + c.rotation.2 * d.z)
                let to = center - c.position, off = simd_length(to - ray * simd_dot(to, ray))
                return off < radius ? SIMD4(200, 100, 30, 255) : SIMD4(repeating: 40)
            }, room: room)
        }
        var hull = VisualHull(cameras, around: [[-3, 0, -3], [3, 0, 3], [0, -3, 0]])
        hull.cells = 48
        let found = hull.surface(views, limit: 1000, seed: 1), distances = found.map { simd_distance($0.position, center) }.sorted()
        #expect(found.count == 1000)
        #expect(distances[10] > radius * 0.95 && distances[500] < radius * 1.3)
        #expect(found.count { abs(Int($0.color.x) - 200) < 20 } > 850) // Not of the room behind
        // Without a silhouette in one camera there is nobody.
        #expect(hull.surface([views[0], views[1], views[2], VisualHull.Silhouette(room, room: room)], limit: 1000, seed: 1).isEmpty)
    }

    /// Guessed depth has a scale and a shift of its own, and some points are hidden behind what the picture shows.
    @Test func depthIsFittedToKnownPoints() throws {
        var random = SeededRandom(state: 4)
        let camera = camera(20)
        func depth(_ x: Float, _ y: Float) -> Float { 3 + 2 * x / 480 + y / 270 }
        func place(_ x: Float, _ y: Float, _ depth: Float) -> SIMD3<Float> {
            let q = SIMD3((SIMD2(x, y) - camera.center) / camera.focal, 1) * depth - camera.translation, r = camera.rotation
            return r.0 * q.x + r.1 * q.y + r.2 * q.z
        }
        var nearness: [Float] = []
        for y in 0..<270 { for x in 0..<480 { let z = depth(Float(x) + 0.5, Float(y) + 0.5); nearness.append((1 / z + 0.1) * 40) } }
        let known = (0..<200).map { i -> SIMD3<Float> in
            let x = Float.random(in: 5...475, using: &random), y = Float.random(in: 5...265, using: &random)
            let off: Float = i % 5 == 0 ? 1.6 : Float.random(in: 0.99...1.01, using: &random)
            return place(x, y, depth(x, y) * off)
        }
        let points = try #require(DepthPoints(camera, nearness: nearness, known: known)).points(picture { _, _ in SIMD4(repeating: 9) })
        #expect(points.count > 20000)
        let errors = points.map { p -> Float in
            let at = camera.project(p.position)!, z = simd_dot(camera.rotation.2, p.position) + camera.translation.z
            return abs(z / depth(at.x, at.y) - 1)
        }
        #expect(errors.max()! < 0.03)
        #expect(DepthPoints(camera, nearness: nearness, known: Array(known.prefix(10))) == nil)
    }
}

@Suite(.enabled(if: Benchmark.isDownloaded && Benchmark.isThere(Benchmark.depthModel))) struct FlashDepthTests {
    /// Compared with MPS-FlashDepth, which agrees with the authors' version.
    @Test func matchesTheOriginal() throws {
        let device = MTLCreateSystemDefaultDevice()!, set = try PhotoSet([PhotoInfo(Benchmark.root.appending(path: "tandt_db/tandt/truck/images/000001.jpg"))], device: device)
        let info = set.infos[0], size = FlashDepth.inputSize(width: info.width, height: info.height)
        #expect(size == (924, 518))
        var found: [Float] = []
        try set.process([0], { _ in (.crop(origin: .zero, size: [Float(info.width), Float(info.height)]), size.width, size.height) }) {
            found = try FlashDepth(device: device, weights: Benchmark.depthModel).predict($0[0].image)
        }
        let expected: [[Float]] = [[0.91, 2.01, 0.15, 2.87, 3.79], [1.12, 23.41, 17.49, 4.81, 5.71], [10.48, 11.48, 22.71, 27.05, 13.14], [28.95, 29.5, 30.48, 31.19, 31.93]]
        for (j, row) in expected.enumerated() { for (i, value) in row.enumerated() { #expect(abs(found[(37 + 148 * j) * 924 + 66 + 198 * i] - value) < 0.06) } }
    }
}
