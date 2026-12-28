import Foundation
import GossamerTracking
import Metal
import Testing
import simd
@testable import GossamerCore

/// Real photos and COLMAP's geometry of Truck.
@Suite(.enabled(if: Benchmark.isDownloaded)) struct RefineTests {
    static let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck")

    private func nudged(_ camera: Camera, degrees: Float, distance: Float, _ random: inout SeededRandom) -> Camera {
        func direction() -> SIMD3<Float> { simd_normalize(SIMD3.random(in: -1...1, using: &random)) }
        let turn = simd_float3x3(simd_quatf(angle: degrees * .pi / 180, axis: direction()))
        let r = simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2]) * turn, rows = r.transpose
        let center = camera.position + distance * direction()
        var copy = camera
        (copy.rotation, copy.translation) = ((rows[0], rows[1], rows[2]), -(r * center))
        return copy
    }

    @Test func featuresFollowARotatedPhoto() throws {
        let photo = try Photo(contentsOf: Self.folder.appending(path: "images/000001.jpg")).referenceTriangle(490, 273)
        let (w, h) = (photo.width, photo.height)
        // A quarter turn is exact, so the same features must come back: (x, y) moves to (h - y, x).
        var pixels = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h { for x in 0..<w { for c in 0..<4 { pixels[(x * h + h - 1 - y) * 4 + c] = photo.rgba[(y * w + x) * 4 + c] } } }
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!), processor = try ImageProcessor(gpu: gpu)
        let found = try FeatureFinder(gpu: gpu).find([processor.upload(photo), processor.upload(Photo(width: h, height: w, rgba: pixels))])
        let (a, b) = (found[0], found[1])
        #expect(a.count > 300)
        let matches = try FeatureMatcher(gpu: gpu, features: [a, b]).match([(0, 1)])[0]
        try #require(!matches.isEmpty)
        let errors = matches.map { simd_distance(SIMD2(Float(h) - a.positions[$0.a].y, a.positions[$0.a].x), b.positions[$0.b]) }.sorted()
        #expect(matches.count > a.count / 2, "\(matches.count) of \(a.count)")
        #expect(errors[errors.count / 2] < 0.1 && errors[errors.count * 9 / 10] < 0.5, "\(errors[errors.count / 2]) \(errors[errors.count * 9 / 10])")
    }

    /// Half as wide is how a surface looks from 60 degrees to the side.
    @Test func slantedFeaturesFollowASqueezedPhoto() throws {
        let photo = try Photo(contentsOf: Self.folder.appending(path: "images/000001.jpg")), (w, h) = (photo.width / 2, photo.height)
        var pixels = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h { for x in 0..<w { for c in 0..<3 {
            let at = (y * photo.width + 2 * x) * 4 + c
            pixels[(y * w + x) * 4 + c] = UInt8((Int(photo.rgba[at]) + Int(photo.rgba[at + 4])) / 2)
        } } }
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!), processor = try ImageProcessor(gpu: gpu)
        let images = [try processor.upload(photo), try processor.upload(Photo(width: w, height: h, rgba: pixels))], finder = try FeatureFinder(gpu: gpu)
        func right(_ slanted: Bool) throws -> Int {
            let found = try finder.find(images, slanted: slanted), (a, b) = (found[0], found[1])
            return try FeatureMatcher(gpu: gpu, features: found).match([(0, 1)])[0].count { simd_distance(a.positions[$0.a] * SIMD2(0.5, 1), b.positions[$0.b]) < 2 }
        }
        let (plain, slanted) = (try right(false), try right(true))
        #expect(slanted > 2 * plain && slanted > 200, "\(slanted) and \(plain)")
        let left = try finder.find(images, slanted: true) { _, at in at.x < 100 }
        #expect(left.allSatisfy { $0.count > 0 && $0.positions.allSatisfy { $0.x < 100 } })
    }

    /// Truck's sky has areas of exactly one color, where gradients have no direction. One malformed descriptor there would
    /// look like the best match of everything.
    @Test func descriptorsHaveUnitLength() throws {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!), processor = try ImageProcessor(gpu: gpu)
        let photos = try ["000002", "000008"].map { try processor.upload(Photo(contentsOf: Self.folder.appending(path: "images/\($0).jpg"))) }
        for found in try FeatureFinder(gpu: gpu).find(photos) {
            #expect(found.count > 1000)
            let lengths = (0..<found.count).map { i -> Float in
                found.descriptors[i * 128..<(i + 1) * 128].reduce(0) { $0 + Float($1) * Float($1) }.squareRoot() / 512
            }
            #expect(lengths.min()! > 0.95 && lengths.max()! < 1.01, "\(lengths.min()!) \(lengths.max()!)")
        }
    }

    /// The largest features of a photo may crowd in one place, but every part of it should have some.
    @Test func featuresSpreadOverThePhoto() throws {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!), photo = try ImageProcessor(gpu: gpu).upload(Photo(contentsOf: Self.folder.appending(path: "images/000008.jpg")))
        let finder = try FeatureFinder(gpu: gpu), all = try finder.find([photo], limit: 100_000)[0], some = try finder.find([photo], limit: 1000)[0]
        #expect(all.count > 5000 && some.count <= 1000 && some.count > 900)
        func parts(_ features: Features) -> [SIMD2<Int>: Int] {
            features.positions.reduce(into: [:]) { $0[SIMD2(Int($1.x), Int($1.y)) &* 16 / max(photo.width, photo.height), default: 0] += 1 }
        }
        let there = parts(all).filter { $0.value >= 10 }, kept = parts(some)
        #expect(there.keys.allSatisfy { kept[$0, default: 0] >= 2 }, "\(there.keys.filter { kept[$0, default: 0] < 2 })")
    }

    @Test func choleskySolves() {
        let n = 150
        var random = SeededRandom(state: 1)
        let m = (0..<n * n).map { _ in Double.random(in: -1...1, using: &random) }, x = (0..<n).map { Double($0) - 100 }
        var a = [Double](repeating: 0, count: n * n)
        var b = [Double](repeating: 0, count: n)
        for i in 0..<n {
            for j in 0..<n {
                var sum: Double = i == j ? 1 : 0
                for k in 0..<n { sum += m[i * n + k] * m[j * n + k] }
                a[i * n + j] = sum
                b[i] += sum * x[j]
            }
        }
        #expect(solveSymmetric(&a, &b, n))
        #expect(zip(b, x).allSatisfy { abs($0 - $1) < 1e-6 })
        var bad = [Double](repeating: 1, count: 4), c = [1.0, 1]
        bad[0] = -1
        #expect(!solveSymmetric(&bad, &c, 2))
    }

    @Test func descriptorBytesBecomeHalves() {
        #expect(FeatureMatcher.halves == (0..<256).map { (Float16($0) / 512).bitPattern })
    }

    /// Observations computed from COLMAP's cameras and points have an exact answer, which the solver must find again.
    @Test func bundleAdjustmentRecoversNudgedCameras() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        let cameras = stride(from: 0, to: 60, by: 4).map { scene.train[$0].camera }
        var random = SeededRandom(state: 2)
        let points = scene.points.shuffled(using: &random).prefix(3000).map(\.position)
        var tracks: [Track] = [], start: [SIMD3<Float>] = []
        for p in points {
            var track = Track(observations: [])
            for (i, c) in cameras.enumerated() {
                let q = SIMD3(simd_dot(c.rotation.0, p), simd_dot(c.rotation.1, p), simd_dot(c.rotation.2, p)) + c.translation
                guard q.z > 0.5 else { continue }
                let at = c.focal * SIMD2(q.x, q.y) / q.z + c.center
                if at.x > 0, at.y > 0, at.x < Float(c.width), at.y < Float(c.height) { track.observations.append(.init(photo: i, position: at)) }
            }
            if track.observations.count >= 3 { tracks.append(track); start.append(p + 0.02 * SIMD3.random(in: -1...1, using: &random)) }
        }
        let moved = cameras.map { camera -> Camera in
            var c = nudged(camera, degrees: 1, distance: 0.05, &random)
            c.focal *= 1.02
            return c
        }
        var solver = BundleAdjuster(cameras: moved, points: start, tracks: tracks)
        solver.solve(scale: 4, iterations: 60)
        let result = PoseComparison(estimated: solver.cameras, reference: cameras)
        #expect(result.rotationErrors.max()! < 0.01 && result.positionErrors.max()! < 1e-3 && abs(result.focalRatio - 1) < 1e-3, "\(result)")
    }

    /// As above, with photos from two lenses that bend differently, one of them zoomed in.
    @Test func bundleAdjustmentFindsTwoLenses() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        var cameras = stride(from: 0, to: 60, by: 4).map { scene.train[$0].camera }
        let truth = [Distortion(k1: -0.12, k2: 0.03), Distortion(k1: 0.05, k2: -0.01)], lenses = cameras.indices.map { $0 % 3 == 0 ? 1 : 0 }
        for i in cameras.indices where lenses[i] == 1 { cameras[i].focal *= 1.3 }
        var random = SeededRandom(state: 6), tracks: [Track] = [], start: [SIMD3<Float>] = []
        for p in scene.points.shuffled(using: &random).prefix(3000).map(\.position) {
            var track = Track(observations: [])
            for (i, c) in cameras.enumerated() {
                guard let straight = c.project(p) else { continue }
                let ray = (straight - c.center) / c.focal, at = truth[lenses[i]].apply(ray) * c.focal + c.center
                if simd_length(ray) < 1.1, at.x > 0, at.y > 0, at.x < Float(c.width), at.y < Float(c.height) { track.observations.append(.init(photo: i, position: at)) }
            }
            if track.observations.count >= 3 { tracks.append(track); start.append(p + 0.01 * SIMD3.random(in: -1...1, using: &random)) }
        }
        let moved = cameras.map { camera -> Camera in
            var c = nudged(camera, degrees: 0.5, distance: 0.03, &random)
            c.focal *= 1.02
            return c
        }
        var solver = BundleAdjuster(cameras: moved, lenses: lenses, distortions: [Distortion(), Distortion()], bends: [true, true], points: start, tracks: tracks)
        solver.solve(scale: 4, iterations: 60)
        let result = PoseComparison(estimated: solver.cameras, reference: cameras)
        #expect(result.rotationErrors.max()! < 0.02 && result.positionErrors.max()! < 2e-3, "\(result)")
        for (a, b) in zip(solver.distortions, truth) { #expect(abs(a.k1 - b.k1) < 2e-3 && abs(a.k2 - b.k2) < 2e-3, "\(a)") }
        for (a, b) in zip(solver.cameras, cameras) { #expect(simd_length(a.focal / b.focal - 1) < 1e-3) }
        // Lenses told not to bend must keep their values.
        var rigid = BundleAdjuster(cameras: moved, lenses: lenses, distortions: truth, bends: [false, false], points: start, tracks: tracks)
        rigid.solve(scale: 4, iterations: 5)
        #expect(zip(rigid.distortions, truth).allSatisfy { abs($0.k1 - $1.k1) < 1e-6 && abs($0.k2 - $1.k2) < 1e-6 })
    }

    /// Phones crop off center, a little differently each time.
    @Test func bundleAdjustmentFindsTheCenterOfEachPhoto() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        var random = SeededRandom(state: 9), tracks: [Track] = [], start: [SIMD3<Float>] = []
        let cameras = stride(from: 0, to: 60, by: 4).map { i -> Camera in
            var c = scene.train[i].camera
            c.center = SIMD2(Float(c.width), Float(c.height)) / 2 + SIMD2(40, -70) + SIMD2(.random(in: -8...8, using: &random), .random(in: -8...8, using: &random))
            return c
        }
        for p in scene.points.shuffled(using: &random).prefix(3000).map(\.position) {
            var track = Track(observations: [])
            for (i, c) in cameras.enumerated() {
                if let at = c.project(p), at.x > 0, at.y > 0, at.x < Float(c.width), at.y < Float(c.height) { track.observations.append(.init(photo: i, position: at)) }
            }
            if track.observations.count >= 3 { tracks.append(track); start.append(p + 0.01 * SIMD3.random(in: -1...1, using: &random)) }
        }
        let centered = cameras.map { camera -> Camera in
            var c = nudged(camera, degrees: 0.3, distance: 0.02, &random)
            c.center = SIMD2(Float(c.width), Float(c.height)) / 2
            return c
        }
        func largestShift(_ solver: BundleAdjuster) -> Float { zip(solver.cameras, cameras).map { simd_distance($0.center, $1.center) }.max()! }
        var solver = BundleAdjuster(cameras: centered, shifts: true, points: start, tracks: tracks)
        solver.solve(scale: 4, iterations: 60)
        // Each solve looks for the centers near where the last one found them, like the rounds of the refinement do.
        for _ in 0..<3 {
            solver = BundleAdjuster(cameras: solver.cameras, shifts: true, points: solver.points, tracks: tracks)
            solver.solve(scale: 4, iterations: 60)
        }
        let result = PoseComparison(estimated: solver.cameras, reference: cameras)
        #expect(largestShift(solver) < 1 && result.rotationErrors.max()! < 0.05, "\(largestShift(solver)) \(result)")
        // Without `shifts` they stay where they are.
        var fixed = BundleAdjuster(cameras: cameras, points: start, tracks: tracks)
        fixed.solve(scale: 4, iterations: 5)
        #expect(largestShift(fixed) == 0)
    }

    /// Real photos, bent as a strong lens would, with only half of the cameras known roughly.
    @Test func refinementFindsTheDistortion() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        let truth = Distortion(k1: -0.15, k2: 0.02), zoom: Float = 1.25, reference = (0..<12).map { scene.train[$0 * 2] }
        var random = SeededRandom(state: 7)
        let bent = try concurrentMap(reference.count) { try Photo(contentsOf: reference[$0].url).bent(truth, reference[$0].camera, zoom: zoom) }
        let processor = try ImageProcessor(gpu: GPU(device: MTLCreateSystemDefaultDevice()!)), images = try bent.map { try processor.upload($0) }
        let shots = reference.enumerated().map { i, view -> CameraRefiner.Shot in
            var c = nudged(view.camera, degrees: 0.7, distance: 0.03, &random)
            c.focal *= zoom * 1.02
            return .init(url: view.url, start: i % 2 == 0 ? c : nil, guess: c)
        }
        let refiner = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!)
        let result = try refiner.refine(shots, pairs: (0..<12).flatMap { i in (i + 1..<12).map { (i, $0) } }, bends: true) { body in
            try body(images.enumerated().map { ($0.offset, $0.element) })
        }
        try #require(result.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: result.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.4 && comparison.positionErrors.max()! < 0.02 && abs(comparison.focalRatio / zoom - 1) < 0.01,
                "\(comparison) \(refiner.log)")
        // k1 and k2 trade off against each other, so compare where they put the pixels.
        let c = result.views[0].camera, corner = c.center / c.focal
        for share in [Float(0.3), 0.6, 0.9] {
            #expect(simd_distance(result.distortions[0].apply(corner * share), truth.apply(corner * share)) * c.focal.x < 1.5, "\(result.distortions[0]) \(refiner.log)")
        }
    }

    /// Real photos, made brighter, darker, warmer and cooler by known amounts, as an automatic camera would.
    @Test func measuresExposureAndWhiteBalance() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false), views = (0..<14).map { scene.train[$0 * 2] }
        var random = SeededRandom(state: 8)
        let truth = views.map { _ in SIMD3<Float>(repeating: exp2(.random(in: -0.6...0.3, using: &random))) * SIMD3(.random(in: 0.85...1.15, using: &random), 1, .random(in: 0.85...1.15, using: &random)) }
        let processor = try ImageProcessor(gpu: GPU(device: MTLCreateSystemDefaultDevice()!)), size = views[0].camera
        func refine(_ gains: [SIMD3<Float>]) throws -> [SIMD3<Float>] {
            var images: [PixelImage] = []
            try PhotoSet(views.map { try PhotoInfo($0.url) }, processor: processor).process(Array(views.indices), { _ in
                (.crop(origin: .zero, size: [Float(size.width), Float(size.height)]), size.width, size.height)
            }) { images += $0.map(\.image) }
            for (image, gain) in zip(images, gains) {
                let pixels = image.pixels.contents().assumingMemoryBound(to: UInt8.self)
                for i in 0..<image.width * image.height {
                    let color = ColorMatch.apply(gain, to: SIMD3(Float(pixels[i * 4]), Float(pixels[i * 4 + 1]), Float(pixels[i * 4 + 2])))
                    for c in 0..<3 { pixels[i * 4 + c] = UInt8(min(color[c] + 0.5, 255)) }
                }
            }
            let shots = views.map { CameraRefiner.Shot(url: $0.url, start: $0.camera, guess: $0.camera) }
            let result = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!).refine(shots, pairs: (0..<14).flatMap { i in (i + 1..<14).map { (i, $0) } }, bends: false) { body in
                try body(images.enumerated().map { ($0.offset, $0.element) })
            }
            #expect(result.leftOut.isEmpty && result.support.min()! > 200)
            return result.gains
        }
        // The photos may differ a little already.
        let before = try refine([SIMD3<Float>](repeating: .one, count: 14)), after = try refine(truth)
        #expect(before.allSatisfy { simd_reduce_max(simd_abs($0 - 1)) < 0.15 }, "\(before)")
        let products = (0..<14).map { after[$0] * truth[$0] / before[$0] }, mean = products.reduce(.zero, +) / 14
        for p in products { #expect(simd_reduce_max(simd_abs(p / mean - 1)) < 0.04, "\(p / mean)") }
    }

    /// Truck, plus photos that can't belong: other places, one without details, and two of another place that match each other.
    @Test(.enabled(if: Benchmark.hasStump)) func saysWhyPhotosAreLeftOut() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false), stump = try ColmapScene(folder: Benchmark.stump, images: "images_4", holdOut: false)
        let views = (0..<12).map { scene.train[$0 * 2] }, c = views[0].camera
        let processor = try ImageProcessor(gpu: GPU(device: MTLCreateSystemDefaultDevice()!))
        func fitted(_ url: URL) throws -> PixelImage {
            var image: PixelImage?
            try PhotoSet([PhotoInfo(url)], processor: processor).process([0], { _ in (.crop(origin: .zero, size: [Float(c.width), Float(c.height)]), c.width, c.height) }) { image = $0[0].image }
            return image!
        }
        var images = try views.map { try fitted($0.url) }
        images += [try fitted(stump.train[0].url), try fitted(stump.train[1].url), try fitted(stump.train[2].url)]
        images.append(try processor.upload(Photo(width: c.width, height: c.height, rgba: [UInt8](repeating: 128, count: c.width * c.height * 4))))
        let shots = images.indices.map { CameraRefiner.Shot(url: views[min($0, 11)].url, start: $0 < 12 ? views[$0].camera : nil, guess: c) }
        let result = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!).refine(shots, pairs: (0..<16).flatMap { i in (i + 1..<16).map { (i, $0) } }, bends: false) { body in
            try body(images.enumerated().map { ($0.offset, $0.element) })
        }
        #expect(result.leftOut.map(\.photo) == [12, 13, 14, 15])
        #expect(result.leftOut.prefix(3).allSatisfy { $0.reason == .onlyMatchesLeftOut }, "\(result.leftOut)")
        #expect(result.leftOut.last?.reason == .noDetail)
    }

    /// Points on a scene's subject say nothing about photos that look away from it, as some of Stump's do.
    @Test func photosWithoutPointsStillGetPartners() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        let cameras = scene.train.map(\.camera), away = 40
        let c = cameras[away]
        let behind = scene.points.map(\.position).filter { simd_dot($0 - c.position, c.rotation.2) < 0 }
        let partners = CameraRefiner.overlapping(cameras, behind, neighbors: 24).filter { $0.0 == away || $0.1 == away }
        #expect(partners.count >= 24)
        let directions = partners.map { simd_dot(cameras[$0.0].rotation.2, cameras[$0.1].rotation.2) }
        #expect(directions.max()! > 0.98)
    }

    /// The whole refinement on real photos, starting as far off as VGGT is.
    @Test func refinementMatchesColmap() throws {
        let scene = try ColmapScene(folder: Self.folder, images: "images", holdOut: false)
        let reference = (0..<12).map { scene.train[$0 * 2] }
        var random = SeededRandom(state: 3)
        let start = reference.map { view -> ColmapScene.View in
            var c = nudged(view.camera, degrees: 0.7, distance: 0.03, &random)
            c.focal *= 1.014
            return .init(url: view.url, camera: c)
        }
        let result = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!).refine(start, points: scene.points)
        let comparison = PoseComparison(estimated: result.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        // So few photos say less about their principal points than COLMAP assumes.
        #expect(comparison.rotationErrors.max()! < 0.25 && comparison.positionErrors.max()! < 0.02, "\(comparison)")
        #expect(result.points.count > 1000)
    }
}

@Suite(.enabled(if: Benchmark.isDownloaded)) struct PlacementTests {
    static let scene = try! ColmapScene(folder: RefineTests.folder, images: "images", holdOut: false)

    /// COLMAP's points seen by one of its cameras, with 40% of the positions wrong.
    @Test func findsACameraDespiteWrongMatches() {
        var random = SeededRandom(state: 4)
        for index in [0, 90, 200] {
            let camera = Self.scene.train[index].camera
            var points: [SIMD3<Float>] = [], positions: [SIMD2<Float>] = []
            for p in Self.scene.points.map(\.position).shuffled(using: &random) where points.count < 200 {
                guard var at = camera.project(p), at.x > 0, at.y > 0, at.x < Float(camera.width), at.y < Float(camera.height) else { continue }
                if points.count % 5 < 2 { at = SIMD2(.random(in: 0..<Float(camera.width), using: &random), .random(in: 0..<Float(camera.height), using: &random)) }
                points.append(p)
                positions.append(at)
            }
            var start = camera
            (start.rotation, start.translation) = (([1, 0, 0], [0, 1, 0], [0, 0, 1]), .zero)
            let found = CameraPlacement.place(start, points: points, positions: positions)
            #expect(found != nil && found!.inliers.count >= 120)
            guard let found else { continue }
            #expect(simd_distance(found.camera.position, camera.position) < 1e-3 && simd_distance(found.camera.rotation.2, camera.rotation.2) < 1e-4)
        }
    }

    @Test func refusesRandomMatches() {
        var random = SeededRandom(state: 5)
        let camera = Self.scene.train[0].camera, points = Self.scene.points.prefix(100).map(\.position)
        let positions = points.map { _ in SIMD2<Float>(.random(in: 0..<979, using: &random), .random(in: 0..<546, using: &random)) }
        #expect(CameraPlacement.place(camera, points: points, positions: positions) == nil)
    }

    /// Two sets of photos that share a single photo could still change size against each other.
    @Test func groupsAreOnlyRigidWithSharedPoints() {
        let left = [[Int]](repeating: [0, 1, 2], count: 30), right = [[Int]](repeating: [2, 3, 4, 5], count: 40)
        #expect(CameraRefiner.rigidGroups(6, left + right) == [[2, 3, 4, 5], [0, 1, 2]])
        #expect(CameraRefiner.rigidGroups(6, left + right + [[Int]](repeating: [1, 2, 3], count: 25)) == [[0, 1, 2, 3, 4, 5]])
        #expect(CameraRefiner.rigidGroups(3, [[0, 1]]) == [])
    }

    /// Starting with a third of the cameras must lead to the same place as starting with all of them.
    @Test func placesPhotosWithoutACamera() throws {
        let reference = (0..<18).map { Self.scene.train[$0 * 2] }, urls = reference.map(\.url), cameras = reference.map { Optional($0.camera) }
        let pairs = (0..<18).flatMap { i in (i + 1..<18).map { (i, $0) } }
        let refiner = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!)
        let all = try refiner.refine(urls, cameras: cameras, pairs: pairs)
        let some = try refiner.refine(urls, cameras: cameras.enumerated().map { $0 % 3 == 0 ? $1 : nil }, pairs: pairs)
        try #require(all.leftOut.isEmpty && some.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: some.views.map(\.camera), reference: all.views.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.05 && comparison.positionErrors.max()! < 0.005, "\(comparison)")
        let colmap = PoseComparison(estimated: some.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(colmap.rotationErrors.max()! < 0.5, "\(colmap)")
    }

    /// Two sets of photos, each right by itself, but the smaller one starts in the wrong place next to the other. Only trying
    /// again puts it where it belongs.
    @Test func placesASetThatStartsInTheWrongPlaceAgain() throws {
        // Neighbors only, so that most photos of the smaller set have nothing in common with the larger one.
        let reference = (0..<24).map { Self.scene.train[$0 * 2] }, pairs = (0..<24).flatMap { i in (i + 1..<min(i + 4, 24)).map { (i, $0) } }
        let wrong = Similarity(scale: 1, rotation: simd_quatf(angle: 0.75, axis: [0, 1, 0]), translation: [-6, 2, 0])
        let cameras = reference.enumerated().map { Optional($0 < 14 ? $1.camera : wrong.applied(to: $1.camera)) }
        let refiner = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!)
        let once = try refiner.refine(reference.map(\.url), cameras: cameras, pairs: pairs, retries: 0)
        #expect(once.photos == Array(0..<14))
        let again = try refiner.refine(reference.map(\.url), cameras: cameras, pairs: pairs, retries: 1)
        try #require(again.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: again.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.5, "\(comparison)")
    }

    /// One photo starts well away from its true place. Its neighbors must bring it back.
    @Test func correctsAPhotoThatStartsInTheWrongPlace() throws {
        let reference = (0..<12).map { Self.scene.train[$0 * 2] }, pairs = (0..<12).flatMap { i in (i + 1..<12).map { (i, $0) } }
        var cameras = reference.map { Optional($0.camera) }
        let turn = simd_float3x3(simd_quatf(angle: 0.5, axis: [0, 1, 0])), rows = cameras[5]!.rotation
        cameras[5]!.rotation = (turn * rows.0, turn * rows.1, turn * rows.2)
        let result = try CameraRefiner(device: MTLCreateSystemDefaultDevice()!).refine(reference.map(\.url), cameras: cameras, pairs: pairs)
        try #require(result.leftOut.isEmpty)
        let comparison = PoseComparison(estimated: result.views.map { aimed($0.camera) }, reference: reference.map(\.camera))
        #expect(comparison.rotationErrors.max()! < 0.3 && comparison.positionErrors.max()! < 0.02, "\(comparison)")
    }
}

/// The camera turned to look along the ray through the middle of its image, with its principal point there. COLMAP keeps
/// principal points in the middle, and makes up for it by turning the camera, so this is what compares with its cameras.
func aimed(_ camera: Camera) -> Camera {
    let middle = SIMD2(Float(camera.width), Float(camera.height)) / 2, off = (middle - camera.center) / camera.focal
    let turn = simd_float3x3(simd_quatf(from: simd_normalize(SIMD3(off, 1)), to: SIMD3(0, 0, 1)))
    let r = turn * simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2]), rows = r.transpose
    return Camera(rotation: (rows[0], rows[1], rows[2]), translation: turn * camera.translation, focal: camera.focal, center: middle, width: camera.width, height: camera.height)
}
