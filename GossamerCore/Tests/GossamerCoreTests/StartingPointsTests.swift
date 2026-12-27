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

    private func silhouette(_ now: PixelImage, room: PixelImage, people: [UInt8]? = nil) throws -> VisualHull.Silhouette {
        let people = people.map { device.makeBuffer(bytes: $0, length: $0.count)! }
        return try MovingGPU(gpu: GPU(device: device)).silhouettes([(now, room, people)], findsPeople: people != nil)[0]
    }

    @Test func silhouetteIgnoresNoiseAndSpecks() throws {
        let room = picture { x, y in SIMD4(repeating: UInt8(100 + (x + y) % 8)) }
        let now = picture { x, y in
            if (200..<260).contains(x), (100..<180).contains(y), !(225..<230).contains(x) { return SIMD4(20, 180, 60, 255) } // With a gap to close
            return x == 50 && y == 50 ? SIMD4(repeating: 255) : SIMD4(repeating: UInt8(100 + (x * 3 + y) % 8))
        }
        let mask = try silhouette(now, room: room).mask
        #expect(mask[140 * 480 + 227] == 1 && mask[140 * 480 + 210] == 1)
        #expect(mask[50 * 480 + 50] == 0 && mask[20 * 480 + 400] == 0)
        #expect((60 * 80..<72 * 92).contains(mask.count { $0 == 1 }))
    }

    @Test func silhouetteOfPeopleIsWhereTheyAre() throws {
        // They look just like the room, which hid them before.
        let room = picture { x, y in SIMD4(repeating: UInt8(100 + (x + y) % 8)) }
        #expect(try !silhouette(room, room: room).mask.contains(1))
        var people = [UInt8](repeating: 0, count: 480 * 270)
        for y in 100..<180 { for x in 200..<260 { people[y * 480 + x] = 1 } }
        let found = try silhouette(room, room: room, people: people)
        #expect(found.mask.count { $0 == 1 } == 64 * 84 && found.core.count { $0 == 1 } == 56 * 76)
        #expect(try People(gpu: GPU(device: device)).masks([(room.pixels, 480, 270)])[0] == nil)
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
    @Test func peopleWhoStayAreNotPartOfTheRoom() throws {
        let frames = (0..<10).map { k in picture { x, _ in SIMD4(repeating: x < 100 && k < 7 || x >= 400 ? 200 : UInt8(48 + k % 5)) }.pixels }
        let masks = (0..<10).map { k -> [UInt8] in (0..<270 * 480).map { i in i % 480 < 100 && k < 7 || i % 480 >= 400 ? 1 : 0 } }
        let (room, hidden) = try MovingGPU(gpu: GPU(device: device)).room(frames, people: masks.map { device.makeBuffer(bytes: $0, length: $0.count)! })
        let colors = room.array(of: SIMD4<UInt8>.self, count: 480 * 270)
        #expect(colors.indices.allSatisfy { i in i % 480 < 400 ? (48...52).contains(colors[i].x) && hidden[i] == 0 : colors[i].x == 200 && hidden[i] == 1 })
    }

    /// A ball in front of four cameras. What they see it in front of is a bit larger than the ball.
    @Test func hullIsWhereAllSeeSomebody() throws {
        let cameras = [-75, -25, 25, 75].map { camera(Float($0)) }, center = SIMD3<Float>(0.2, -1, 0.1), radius: Float = 0.5
        let room = picture { _, _ in SIMD4(repeating: 40) }
        let views = try cameras.map { c in
            try silhouette(picture { x, y in
                let d = SIMD3((SIMD2(Float(x), Float(y)) + 0.5 - c.center) / c.focal, 1), ray = simd_normalize(c.rotation.0 * d.x + c.rotation.1 * d.y + c.rotation.2 * d.z)
                let to = center - c.position, off = simd_length(to - ray * simd_dot(to, ray))
                return off < radius ? SIMD4(200, 100, 30, 255) : SIMD4(repeating: 40)
            }, room: room)
        }
        var hull = VisualHull(cameras, around: [[-3, 0, -3], [3, 0, 3], [0, -3, 0]])
        hull.cells = 48
        let gpu = try MovingGPU(gpu: GPU(device: device)), found = try hull.surfaces([views], limit: 1000, gpu)[0], distances = found.map { simd_distance($0.position, center) }.sorted()
        #expect(found.count == 1000)
        #expect(distances[10] > radius * 0.95 && distances[500] < radius * 1.3)
        #expect(found.count { abs(Int($0.color.x) - 200) < 20 } > 850) // Not of the room behind
        // Without a silhouette in one camera there is nobody.
        #expect(try hull.surfaces([[views[0], views[1], views[2], silhouette(room, room: room)]], limit: 1000, gpu)[0].isEmpty)
    }

    static func depth(_ x: Float, _ y: Float) -> Float { 3 + 2 * x / 480 + y / 270 }
    /// Depth of a slanted wall, off by a factor
    static func map(_ camera: Camera, times factor: Float = 1) -> DepthMap {
        DepthMap(camera: camera, values: (0..<270 * 480).map { depth(Float($0 % 480) + 0.5, Float($0 / 480) + 0.5) * factor })
    }

    /// Depth maps are off by a common factor, and many points are hidden behind what the picture shows.
    @Test func depthIsFittedToKnownPoints() throws {
        var random = SeededRandom(state: 4)
        let camera = camera(20)
        func place(_ x: Float, _ y: Float, _ depth: Float) -> SIMD3<Float> {
            let q = SIMD3((SIMD2(x, y) - camera.center) / camera.focal, 1) * depth - camera.translation, r = camera.rotation
            return r.0 * q.x + r.1 * q.y + r.2 * q.z
        }
        let known = (0..<200).map { i -> SIMD3<Float> in
            let x = Float.random(in: 5...475, using: &random), y = Float.random(in: 5...265, using: &random)
            let off = i % 5 < 3 ? Float.random(in: 1.1...2.5, using: &random) : Float.random(in: 0.99...1.01, using: &random)
            return place(x, y, Self.depth(x, y) * off)
        }
        var maps = [Self.map(camera, times: 0.7)]
        #expect(abs(DepthMap.fit(&maps, to: known) * 0.7 - 1) < 0.01)
        let points = maps[0].points(picture { _, _ in SIMD4(repeating: 9) })
        #expect(points.count > 20000)
        let errors = points.map { p -> Float in
            let at = camera.project(p.position)!, z = simd_dot(camera.rotation.2, p.position) + camera.translation.z
            return abs(z / Self.depth(at.x, at.y) - 1)
        }
        #expect(errors.max()! < 0.02)
        // Too few points say nothing.
        maps = [Self.map(camera, times: 0.7)]
        #expect(DepthMap.fit(&maps, to: Array(known.prefix(10))) == 1)

        // Somebody stands in a third of the picture, nearer than the wall.
        var frame = Self.map(camera, times: 1.3)
        for k in frame.values.indices where k % 480 < 160 { frame.values[k] = 1 }
        var frames = [frame]
        DepthMap.fit(&frames, to: [Self.map(camera)]) { _, at in at.x > 0.34 }
        #expect(abs(frames[0].depth(at: [300, 100]) / Self.depth(300, 100) - 1) < 0.02 && abs(frames[0].values[0] * 1.3 - 1) < 0.02)
    }

    /// Two cameras look at the same wall. One of them claims to see something in front of it, which the other would see too.
    @Test func contradictionsAreDropped() throws {
        let gpu = try MovingGPU(gpu: GPU(device: device))
        let left = Camera(translation: [0.5, 0, 0], focal: [200, 200], center: [100, 50], width: 200, height: 100), right = Camera(translation: [-0.5, 0, 0], focal: [200, 200], center: [100, 50], width: 200, height: 100)
        var maps = [[left, right].map { DepthMap(camera: $0, values: [Float](repeating: 4, count: 20000)) }]
        #expect(try gpu.dropContradictions(&maps) == [[0, 0]])
        for y in 40..<60 { for x in 120..<140 { maps[0][0].values[y * 200 + x] = 2 } }
        let lost = try gpu.dropContradictions(&maps)[0]
        #expect(lost[0] >= 0.02 && lost[0] < 0.045 && lost[1] > 0.015 && lost[1] < 0.045, "\(lost)")
        #expect(maps[0][0].values[50 * 200 + 130] == .infinity && maps[0][0].values[10 * 200 + 130] == 4)
    }

    /// Edges don't count, and neither does what is too far away to tell.
    @Test func depthTargetsLeaveOutEdges() throws {
        var map = Self.map(camera(20))
        for k in map.values.indices { if k % 480 < 100 { map.values[k] = 1 } else if k % 480 >= 400 { map.values[k] = .infinity } }
        let (values, nearness) = try #require(map.target()), row = values[100 * 480..<101 * 480].map { $0 }
        #expect(row[50].y == 1 && abs(Float(row[50].x) - nearness) < 0.01)
        #expect(abs(nearness / Float(row[300].x) / Self.depth(300.5, 100.5) - 1) < 0.01)
        #expect(row[99].y == 0 && row[100].y == 0 && row[101].y == 1 && row[399].y == 0 && row[450].y == 0)
        map.values = map.values.map { _ in .infinity }
        #expect(map.target() == nil)
    }
}

@Suite(.enabled(if: Benchmark.isDownloaded)) struct RoomDepthTests {
    /// Three photos of Truck from known cameras, compared with COLMAP's points. Some of those are hidden behind the truck.
    @Test func depthMatchesKnownCameras() throws {
        let device = MTLCreateSystemDefaultDevice()!, scene = try ColmapScene(folder: Benchmark.root.appending(path: "tandt_db/tandt/truck"), images: "images")
        let network = try RoomDepth(device: device), shots = Array(scene.train.prefix(3)), set = try PhotoSet(shots.map { try PhotoInfo($0.url) }, device: device)
        var views: [(picture: PixelImage, camera: Camera)] = []
        try set.process([0, 1, 2], { i in
            let info = set.infos[i], size = network.inputSize(width: info.width, height: info.height)
            return (.crop(origin: .zero, size: [Float(info.width), Float(info.height)]), size.width, size.height)
        }) { for one in $0 { views.append((one.image, shots[one.photo].camera.resized(width: one.image.width, height: one.image.height))) } }
        var maps = zip(views, try network.predict(views)).map { DepthMap(camera: $0.camera, values: $1) }
        let scale = DepthMap.fit(&maps, to: scene.points.map(\.position))
        #expect(scale > 0.7 && scale < 1.4, "\(scale)")
        for map in maps {
            let ratios = map.ratios(scene.points.map(\.position)).map(\.ratio)
            #expect(abs(try #require(DepthMap.commonRatio(ratios)) - 1) < 0.05)
        }
    }
}
