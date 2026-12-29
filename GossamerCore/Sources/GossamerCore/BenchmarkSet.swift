import Foundation

/// Copies of a benchmark scene for comparing splat trainers: one with all photos, and one without those that are held out.
/// Both keep COLMAP's cameras, points and tracks, with the lens rescaled to the photos' real size, which not every app does itself.
public enum BenchmarkSet {
    public static let all = "all-photos", training = "training-photos"

    /// Writes both to `output`, which must not exist, and returns how many photos each has.
    public static func write(scene folder: URL, images: String, to output: URL) throws -> (all: Int, training: Int) {
        guard !FileManager.default.fileExists(atPath: output.path) else { throw GossamerError.scene("\(output.path) already exists") }
        let scene = try ColmapScene(folder: folder, images: images)
        let source = folder.appending(path: "sparse/0"), root = folder.appending(path: images).standardizedFileURL.path + "/"
        func names(_ views: [ColmapScene.View]) -> [String: ColmapScene.View] {
            Dictionary(uniqueKeysWithValues: views.map { (String($0.url.standardizedFileURL.path.dropFirst(root.count)), $0) })
        }
        for (name, views) in [(all, names(scene.train + scene.test)), (training, names(scene.train))] {
            let target = output.appending(path: name), sparse = target.appending(path: "sparse/0")
            try FileManager.default.createDirectory(at: sparse, withIntermediateDirectories: true)
            for (path, view) in views {
                let copy = target.appending(path: "images").appending(path: path)
                try FileManager.default.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.copyItem(at: view.url, to: copy)
            }
            try writeModel(from: source, to: sparse, views: views)
        }
        return (scene.train.count + scene.test.count, scene.train.count)
    }

    private static func writeModel(from source: URL, to target: URL, views: [String: ColmapScene.View]) throws {
        func bytes<T: BitwiseCopyable>(_ value: T) -> Data { withUnsafeBytes(of: value) { Data($0) } }
        let lenses = try ColmapScene.readIntrinsics(source.appending(path: "cameras.bin"))

        var reader = try Reader(source.appending(path: "images.bin"))
        var images = Data(), kept = Set<UInt32>(), sizes: [UInt32: SIMD2<Double>] = [:]
        for _ in 0..<(try reader.read(UInt64.self)) {
            let start = reader.offset, id = try reader.read(UInt32.self)
            try reader.skip(7 * 8)
            let lens = try reader.read(UInt32.self), name = try reader.readString(), header = reader.offset
            let count = try reader.read(UInt64.self), observations = reader.offset
            try reader.skip(24 * Int(count))
            guard let view = views[name], let calibrated = lenses[lens]?.size else { continue }
            let size = SIMD2(Double(view.camera.width), Double(view.camera.height)), scale = size / calibrated
            if let other = sizes[lens], other != size { throw GossamerError.scene("photos of one camera differ in size") }
            sizes[lens] = size
            kept.insert(id)
            images += reader.data[start..<header] + bytes(count)
            var table = [UInt8](reader.data[observations..<reader.offset])
            table.withUnsafeMutableBytes { t in
                for i in 0..<Int(count) {
                    for k in 0..<2 {
                        let at = i * 24 + k * 8
                        t.storeBytes(of: t.loadUnaligned(fromByteOffset: at, as: Double.self) * scale[k], toByteOffset: at, as: Double.self)
                    }
                }
            }
            images += table
        }
        guard kept.count == views.count else { throw GossamerError.scene("photos and cameras do not match") }

        reader = try Reader(source.appending(path: "points3D.bin"))
        var points = Data(), pointCount: UInt64 = 0
        for _ in 0..<(try reader.read(UInt64.self)) {
            let start = reader.offset
            try reader.skip(8 + 3 * 8 + 3 + 8)
            let header = reader.offset
            var track = Data(), length: UInt64 = 0
            for _ in 0..<(try reader.read(UInt64.self)) {
                let entry = reader.offset, image = try reader.read(UInt32.self)
                try reader.skip(4)
                if kept.contains(image) { track += reader.data[entry..<reader.offset]; length += 1 }
            }
            if length == 0 { continue } // Only held-out photos saw it, so nothing kept refers to it.
            points += reader.data[start..<header] + bytes(length) + track
            pointCount += 1
        }

        var cameras = bytes(UInt64(sizes.count))
        for (id, size) in sizes.sorted(by: { $0.key < $1.key }) {
            let focal = lenses[id]!.focal * size / lenses[id]!.size
            cameras += bytes(id) + bytes(Int32(1)) + bytes(UInt64(size.x)) + bytes(UInt64(size.y)) // PINHOLE
            for value in [focal.x, focal.y, size.x / 2, size.y / 2] { cameras += bytes(value) }
        }
        try cameras.write(to: target.appending(path: "cameras.bin"))
        try (bytes(UInt64(kept.count)) + images).write(to: target.appending(path: "images.bin"))
        try (bytes(pointCount) + points).write(to: target.appending(path: "points3D.bin"))
    }
}
