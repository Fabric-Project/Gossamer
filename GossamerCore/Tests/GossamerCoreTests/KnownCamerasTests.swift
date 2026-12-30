import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct KnownCamerasTests
{
    private static func temporary() -> URL
    {
        FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString)")
    }

    private static func photos(_ folder: String, _ names: String) throws -> [PhotoInfo]
    {
        PhotoInfo.collect([Benchmark.root.appending(path: "\(folder)/\(names)")]) { _ in }.photos
    }

    /// Names, places and lenses only agree if points land on what COLMAP saw there.
    @Test(.enabled(if: Benchmark.isDownloaded)) func usesColmapsCameras() throws
    {
        let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck")
        let known = try #require(try KnownCameras.read(in: [folder]))
        let fit = try known.fit(try Self.photos("tandt_db/tandt/truck", "images"))
        #expect(fit.matched == 251 && fit.total == 251 && fit.withoutPhoto == 0 && !fit.isGuess && fit.lensError == 0)
        #expect(fit.reconstruction.medianError > 0 && fit.reconstruction.medianError < 1)
        let found = fit.reconstruction
        let depths = found.points.prefix(5000).compactMap { point -> Float? in
            let camera = found.shots[0].camera
            guard let at = camera.project(point.position), at.x > 0, at.y > 0, at.x < Float(camera.width), at.y < Float(camera.height) else
            {
                return nil
            }
            return simd_dot(camera.rotation.2, point.position) + camera.translation.z
        }
        #expect(1...25 ~= PoseComparison.median(depths))
        #expect(found.shots.reduce(SIMD3<Float>.zero) { $0 + $1.camera.rotation.1 }.y > 0)
    }

    /// What Gossamer saves must come back as it was, also in COLMAP's own space.
    @Test(.enabled(if: Benchmark.isDownloaded), arguments: [true, false]) func savedCamerasComeBack(hasOrigin: Bool) throws
    {
        let photos = try Self.photos("tandt_db/tandt/truck", "images")
        let known = try #require(try KnownCameras.read(in: [Benchmark.root.appending(path: "tandt_db/tandt/truck")]))
        var found = try known.fit(photos).reconstruction
        found.origin = hasOrigin ? found.origin : nil
        found.shots[3].distortion = Distortion(k1: -0.05, k2: 0.01)
        found.shots[3].gain = [1.1, 1, 0.9]
        found.shots.remove(at: 10)
        found.leftOut = [LeftOut(photo: 10, reason: .noMatches)]
        let output = Self.temporary()
        defer { try? FileManager.default.removeItem(at: output) }
        try found.save(to: output, photos: photos)

        let copy = try #require(try KnownCameras.read(in: [output]))
        let back = try copy.fit(photos).reconstruction
        try #require(back.shots.count == 250 && back.points.count == found.points.count)
        #expect(back.leftOut.map(\.photo) == [10] && (back.origin != nil) == hasOrigin)
        for (a, b) in zip(back.shots, found.shots)
        {
            #expect(a.photo == b.photo && a.support == b.support && a.gain == b.gain && a.distortion == b.distortion)
            #expect(simd_distance(a.camera.position, b.camera.position) < 1e-4)
            #expect(simd_distance(a.camera.rotation.2, b.camera.rotation.2) < 1e-5)
            #expect(simd_distance(a.camera.focal, b.camera.focal) < 1e-3)
        }
        #expect(copy.saved?.findMedia(from: output).found.count == 251)
        if hasOrigin
        {
            // Other tools find what COLMAP wrote.
            #expect(simd_distance(copy.shots[0].position, known.shots[0].position) < 1e-4)
        }
    }

    /// Photos and cameras may move together, or only the cameras.
    @Test func findsMediaThatMoved() throws
    {
        let manager = FileManager.default
        let old = Self.temporary()
        let new = Self.temporary()
        defer { [old, new].forEach { try? manager.removeItem(at: $0) } }
        try manager.createDirectory(at: old.appending(path: "photos"), withIntermediateDirectories: true)
        let photo = old.appending(path: "photos/1.jpg")
        try Data().write(to: photo)
        let media = SavedCameras.Media(photo, from: old.appending(path: "Cameras"))
        #expect(media.relative == "../photos/1.jpg")
        #expect(media.place(from: new.appending(path: "Cameras")) != nil)
        try manager.moveItem(at: old, to: new)
        #expect(media.place(from: new.appending(path: "Cameras"))?.lastPathComponent == "1.jpg")
        #expect(media.place(from: old.appending(path: "Cameras")) == nil)
    }

    @Test func neverReplacesOtherFolders() throws
    {
        let folder = Self.temporary()
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("mine".utf8).write(to: folder.appending(path: "notes.txt"))
        let empty = Reconstruction(shots: [], points: [], leftOut: [], medianError: 0)
        #expect(throws: GossamerError.self) { try empty.save(to: folder, photos: []) }
        #expect(FileManager.default.fileExists(atPath: folder.appending(path: "notes.txt").path))
    }

    @Test func readsText() throws
    {
        let folder = Self.temporary()
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("# lenses\n1 OPENCV 1920 1080 1500 1510 960 540 -0.1 0.02 0.0001 0\n".utf8).write(to: folder.appending(path: "cameras.txt"))
        let images = "# photos\n1 1 0 0 0 0 0 5 1 a photo.jpg\n960 540 7 10 10 -1\n2 1 0 0 0 1 0 5 1 b.jpg\n\n"
        try Data(images.utf8).write(to: folder.appending(path: "images.txt"))
        try Data("7 0 0 0 255 128 0 0.5 1 0\n".utf8).write(to: folder.appending(path: "points3D.txt"))
        let known = try KnownCameras(folder)
        #expect(known.shots.map(\.name) == ["a photo.jpg", "b.jpg"] && known.points.count == 1 && known.saved == nil)
        #expect(known.shots[0].seen == 1 && known.shots[0].error! < 1e-9 && known.shots[1].error == nil)
        #expect(known.shots[1].position == [-1, 0, -5])
        let simple = known.shots[0].lens.simplified()
        #expect(simple.error < 0.5 && abs(simple.distortion.k1 + 0.1) < 0.01)
    }

    /// Only has names, as many as there are
    private static func writeCameras(_ names: [String], to folder: URL) throws
    {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("1 PINHOLE 1920 1080 1500 1500 960 540\n".utf8).write(to: folder.appending(path: "cameras.txt"))
        let images = names.enumerated().map { "\($0.offset + 1) 1 0 0 0 0 0 5 1 \($0.element)\n\n" }.joined()
        try Data(images.utf8).write(to: folder.appending(path: "images.txt"))
        try Data().write(to: folder.appending(path: "points3D.txt"))
    }

    /// Even if there are fewer of them, and without the photos next to them
    @Test func addedCamerasReplaceThoseAmongTheMedia() throws
    {
        let folder = Self.temporary()
        defer { try? FileManager.default.removeItem(at: folder) }
        let (media, added) = (folder.appending(path: "media"), folder.appending(path: "added"))
        try Self.writeCameras(["a.jpg", "b.jpg", "c.jpg"], to: media.appending(path: "sparse/0"))
        try Self.writeCameras(["a.jpg"], to: added.appending(path: "sparse/0"))
        try Data().write(to: media.appending(path: "a.jpg"))
        try Data().write(to: added.appending(path: "other.jpg"))

        #expect(ImportCheck([media]).known?.name == "media")
        let check = ImportCheck([media], cameras: [added])
        #expect(check.known?.name == "added" && check.known?.shots.count == 1)
        #expect(check.photos.map(\.lastPathComponent) == ["a.jpg"] && !check.isReopened)
    }

    /// k1 and k2 can't stand in for a strongly crooked lens, and that must not go unnoticed.
    @Test func tellsHowFarOffALensIs()
    {
        var lens = KnownLens(width: 1920, height: 1080, focal: [1500, 1500], center: [960, 540])
        lens.radial[2] = 0.001
        #expect(lens.simplified().error < 0.5)
        lens.tangential = [0.02, 0.01]
        #expect(lens.simplified().error > 0.5)
    }

    @Test func matchesNames()
    {
        #expect(NameMatcher.match(["/a/1.jpg", "/a/2.jpg"], to: ["2.jpg", "1.jpg"]).places == [0: 1, 1: 0])
        #expect(NameMatcher.match(["/a/l/1.jpg", "/a/r/1.jpg"], to: ["r/1.jpg", "l/1.jpg"]).places == [0: 1, 1: 0])
        #expect(NameMatcher.match(["/a/1.png", "/a/2.png"], to: ["1.jpg", "2.jpg"]).places == [0: 0, 1: 1])
        let takes = NameMatcher.match(["/x/take13_cam02.mov", "/x/take13_cam01.mov"], to: ["take12_cam01.mov", "take12_cam02.mov"])
        #expect(takes.places == [0: 1, 1: 0] && takes.isGuess)
        #expect(NameMatcher.match(["/x/C0031.MP4", "/x/C0044.MP4"], to: ["C0012.MP4", "C0029.MP4"]).places.isEmpty)
        let copies = ["/s/images/1.jpg", "/s/images/2.jpg", "/s/images_2/1.jpg", "/s/images_2/2.jpg", "/s/images/3.jpg"].map {
            URL(fileURLWithPath: $0)
        }
        #expect(NameMatcher.withoutCopies(copies, of: ["1.jpg", "2.jpg"]).map(\.path) == ["/s/images/1.jpg", "/s/images/2.jpg", "/s/images/3.jpg"])
    }

    /// Splats that go back to another tool's space must look the same from cameras that go along.
    @Test func movedSplatsLookTheSame() throws
    {
        let device = MTLCreateSystemDefaultDevice()!
        let model = try SplatModel(
            device: device, geometry: RasterizerTests.scene(count: 200).flatMap(\.floats), rest: RasterizerTests.rest(count: 200))
        let placement = Placement(scale: 1.7, turn: simd_quatd(angle: 1.1, axis: simd_normalize([1, 2, 3])), shift: [3, -2, 1])
        let moved = try model.moved(by: placement, device: device)
        let back = try moved.moved(by: placement.inverse, device: device)
        func floats(_ model: SplatModel) -> [Float]
        {
            Array(UnsafeBufferPointer(start: model.rest.contents().assumingMemoryBound(to: Float.self), count: 200 * 45))
        }
        #expect(zip(floats(model), floats(back)).allSatisfy { abs($0 - $1) < 1e-4 * max(1, abs($0)) })
        let gpu = try GPU(device: device)
        let rasterizer = try Rasterizer(gpu: gpu)
        let camera = Camera(translation: [0, 0, 4], focal: [200, 200], center: [80, 60], width: 160, height: 120)
        let (rotation, translation) = placement.applied(rotation: camera.matrix, translation: SIMD3<Double>(camera.translation))
        var other = camera
        let rows = rotation.transpose
        other.rotation = (SIMD3<Float>(rows[0]), SIMD3<Float>(rows[1]), SIMD3<Float>(rows[2]))
        other.translation = SIMD3<Float>(translation)
        func pixels(_ model: SplatModel, _ camera: Camera) throws -> [SIMD4<Float>]
        {
            let (_, image) = try rasterizer.render(model, camera: camera, degree: 3, settings: RenderSettings())
            try gpu.commit(wait: true)
            return Array(UnsafeBufferPointer(start: image.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: 160 * 120))
        }
        let (first, second) = (try pixels(model, camera), try pixels(moved, other))
        let differences = zip(first, second).map { simd_reduce_max(simd_abs($0 - $1)) }.sorted()
        #expect(first.contains { simd_reduce_max($0) > 0.2 })
        #expect(differences[differences.count * 99 / 100] < 0.01)
    }
}
