import Foundation
import Testing
import simd
import GossamerCore

/// The benchmark scenes. Tests that need them are skipped where they are not downloaded.
enum Benchmark {
    static let root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["GOSSAMER_DATA"]
        ?? URL(fileURLWithPath: #filePath).appending(path: "../../../../../Data").standardized.path)
    static var isDownloaded: Bool { FileManager.default.fileExists(atPath: root.appending(path: "tandt_db/tandt/truck/sparse/0/images.bin").path) }
    static let stump = root.appending(path: "mipnerf360/stump")
    static var hasStump: Bool { isDownloaded && FileManager.default.fileExists(atPath: stump.appending(path: "sparse/0/images.bin").path) }
    static let model = URL(fileURLWithPath: #filePath).appending(path: "../../../../Model/vggt-mu-half.safetensors").standardized
    static var hasModel: Bool { isThere(model) }
    static let depthModel = model.deletingLastPathComponent().appending(path: "flashdepth-s-half.safetensors")
    /// Not only Git LFS's note of where it is
    static func isThere(_ model: URL) -> Bool { ((try? FileManager.default.attributesOfItem(atPath: model.path)[.size] as? Int) ?? 0) > 1_000_000 }
}

@Suite(.enabled(if: Benchmark.isDownloaded)) struct ColmapSceneTests {
    struct Expected: Sendable {
        var folder, images: String
        var train, test, points: Int
        var firstTest, secondTest: String
        var radius: Float
        var size: SIMD2<Int>
        var focal: SIMD2<Float>
        var row0, translation: SIMD3<Float>
    }

    // Read with InstantGS's Python loader. Focal lengths are scaled from the calibrated size to the photo size.
    static let scenes = [
        Expected(folder: "mipnerf360/stump", images: "images_4", train: 109, test: 16, points: 32049,
                 firstTest: "_DSC9213.JPG", secondTest: "_DSC9221.JPG", radius: 4.8763324, size: [1245, 825],
                 focal: [4528.5977 * 1245 / 4978, 4528.07455 * 825 / 3300],
                 row0: [0.98963187, -0.09015859, 0.11180428], translation: [-0.3349559, -2.0984994, 3.7110943]),
        Expected(folder: "mipnerf360/bonsai", images: "images_2", train: 255, test: 37, points: 206613,
                 firstTest: "DSCF5565.JPG", secondTest: "DSCF5573.JPG", radius: 5.1591483, size: [1559, 1039],
                 focal: [3222.70108 / 2, 3222.70108 / 2],
                 row0: [0.45692053, 0.63926841, -0.61851397], translation: [0.25063347, -2.2153003, 3.5911395]),
        Expected(folder: "tandt_db/tandt/truck", images: "images", train: 219, test: 32, points: 136029,
                 firstTest: "000001.jpg", secondTest: "000009.jpg", radius: 5.8479151, size: [979, 546],
                 focal: [1163.25473 * 979 / 1957, 1156.2804 * 546 / 1091],
                 row0: [0.78618803, -0.02878445, 0.61731665], translation: [-1.233242, -0.4709076, 3.9450772]),
    ]

    @Test(arguments: scenes) func readsCamerasPointsAndSplit(expected: Expected) throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: expected.folder), images: expected.images)
        #expect(scene.train.count == expected.train)
        #expect(scene.test.count == expected.test)
        #expect(scene.points.count == expected.points)
        #expect(scene.test[0].url.lastPathComponent == expected.firstTest)
        #expect(scene.test[1].url.lastPathComponent == expected.secondTest)
        #expect(abs(scene.radius - expected.radius) < 1e-4)
        let camera = scene.test[0].camera
        #expect(SIMD2(camera.width, camera.height) == expected.size)
        #expect(simd_distance(camera.focal, expected.focal) < 1e-2)
        #expect(camera.center == SIMD2(Float(expected.size.x), Float(expected.size.y)) / 2)
        #expect(simd_distance(camera.rotation.0, expected.row0) < 1e-6)
        #expect(simd_distance(camera.translation, expected.translation) < 1e-5)
    }

    /// The photo, pose, intrinsics and points agree only if a point lands on a pixel of its own color.
    @Test func pointsLandOnPixelsOfTheirColor() throws {
        let scene = try ColmapScene(folder: Benchmark.root.appending(path: "mipnerf360/bonsai"), images: "images_2")
        let view = scene.test[0]
        let photo = try Photo(contentsOf: view.url)
        try #require(photo.width == view.camera.width && photo.height == view.camera.height)
        // Points hidden behind others say nothing about alignment, so keep the nearest one in each 16x16 patch.
        let c = view.camera
        var nearest: [Int: (depth: Float, x: Int, y: Int, color: SIMD3<UInt8>)] = [:]
        for point in scene.points {
            let p = SIMD3(simd_dot(c.rotation.0, point.position), simd_dot(c.rotation.1, point.position),
                          simd_dot(c.rotation.2, point.position)) + c.translation
            guard p.z > 0.2 else { continue }
            let x = Int((c.focal.x * p.x / p.z + c.center.x).rounded(.down)), y = Int((c.focal.y * p.y / p.z + c.center.y).rounded(.down))
            guard x >= 8, y >= 0, x < c.width - 8, y < c.height else { continue }
            let patch = y / 16 * c.width + x / 16
            if p.z < nearest[patch]?.depth ?? .infinity { nearest[patch] = (p.z, x, y, point.color) }
        }
        #expect(nearest.count > 1000)
        func medianError(offset: Int) -> Int {
            nearest.values.map { point in
                (0..<3).map { abs(Int(photo.rgba[(point.y * c.width + point.x + offset) * 4 + $0]) - Int(point.color[$0])) }.reduce(0, +)
            }.sorted()[nearest.count / 2]
        }
        let errors = [-8, -4, -2, 0, 2, 4, 8].map(medianError)
        #expect(errors[0...3].elementsEqual(errors[0...3].sorted(by: >)) && errors[3...].elementsEqual(errors[3...].sorted()),
                "median color error should form a valley around offset 0: \(errors)")
    }

    @Test func savedCamerasAndPointsReadBack() throws {
        let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck")
        let scene = try ColmapScene(folder: folder, images: "images", holdOut: false)
        let output = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: output) }
        try ColmapScene.write(views: scene.train, points: scene.points, to: output)
        let copy = try ColmapScene(folder: folder, images: "images", sparse: output, holdOut: false)
        try #require(copy.train.count == scene.train.count && copy.points.count == scene.points.count)
        for (a, b) in zip(copy.train, scene.train) {
            #expect(a.url == b.url)
            #expect(simd_distance(a.camera.rotation.2, b.camera.rotation.2) < 1e-6 && simd_distance(a.camera.position, b.camera.position) < 1e-5)
            #expect(simd_distance(a.camera.focal, b.camera.focal) < 1e-3)
        }
        #expect(zip(copy.points, scene.points).allSatisfy { $0.position == $1.position && $0.color == $1.color })
    }
}
