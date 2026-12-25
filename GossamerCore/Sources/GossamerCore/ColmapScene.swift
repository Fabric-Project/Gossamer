import Foundation
import simd

/// Posed photos and sparse points in COLMAP's binary layout, split the way radiance field benchmarks do:
/// every 8th photo by name is held out for testing.
public struct ColmapScene: Sendable {
    public struct View: Sendable {
        public var url: URL
        public var camera: Camera
        public init(url: URL, camera: Camera) { (self.url, self.camera) = (url, camera) }
    }

    public struct Point: Sendable {
        public var position: SIMD3<Float>
        public var color: SIMD3<UInt8>
    }

    public let train, test: [View]
    public let points: [Point]
    /// 1.1 times the largest distance of a training camera from their mean. Position learning rates scale with it.
    public let radius: Float

    /// `sparse` is the folder with the .bin files, `sparse/0` in the scene's folder by default.
    public init(folder: URL, images: String, sparse: URL? = nil, holdOut: Bool = true) throws {
        let sparse = sparse ?? folder.appending(path: "sparse/0")
        let intrinsics = try Self.readIntrinsics(sparse.appending(path: "cameras.bin"))
        let poses = try Self.readPoses(sparse.appending(path: "images.bin"))
            .sorted { ($0.name as NSString).deletingPathExtension < ($1.name as NSString).deletingPathExtension }
        guard poses.count > 1 else { throw GossamerError.scene("\(folder.path): needs at least 2 posed photos") }

        let views = try poses.map { pose in
            guard let lens = intrinsics[pose.camera] else { throw GossamerError.scene("\(pose.name): unknown camera \(pose.camera)") }
            let url = folder.appending(path: images).appending(path: pose.name)
            let size = try PhotoInfo(url)
            let pixels = SIMD2(Double(size.width), Double(size.height))
            // InstantGS uses only the field of view, and centers the principal point.
            return View(url: url, camera: Camera(
                rotation: pose.rotation, translation: pose.translation, focal: SIMD2<Float>(lens.focal * pixels / lens.size),
                center: SIMD2<Float>(pixels / 2), width: size.width, height: size.height))
        }
        train = views.enumerated().filter { !holdOut || $0.offset % 8 != 0 }.map(\.element)
        test = views.enumerated().filter { holdOut && $0.offset % 8 == 0 }.map(\.element)
        points = try Self.readPoints(sparse.appending(path: "points3D.bin"))

        radius = Self.radius(of: train.map(\.camera))
    }

    static func radius(of cameras: [Camera]) -> Float {
        let centers = cameras.map { SIMD3<Double>($0.position) }, mean = centers.reduce(.zero, +) / Double(centers.count)
        return Float(1.1 * centers.map { simd_distance($0, mean) }.max()!)
    }

    private struct Lens { var focal, size: SIMD2<Double> }

    private static func readIntrinsics(_ url: URL) throws -> [UInt32: Lens] {
        var reader = try Reader(url)
        var lenses: [UInt32: Lens] = [:]
        for _ in 0..<(try reader.read(UInt64.self)) {
            let id = try reader.read(UInt32.self), model = try reader.read(Int32.self)
            let size = SIMD2(Double(try reader.read(UInt64.self)), Double(try reader.read(UInt64.self)))
            let fx = try reader.read(Double.self), fy: Double
            switch model {
            case 0: fy = fx                                 // SIMPLE_PINHOLE: f, cx, cy
            case 1: fy = try reader.read(Double.self)       // PINHOLE: fx, fy, cx, cy
            default: throw GossamerError.scene("\(url.path): camera model \(model) has lens distortion; undistort the photos first")
            }
            try reader.skip(16)
            lenses[id] = Lens(focal: [fx, fy], size: size)
        }
        return lenses
    }

    private struct Pose {
        var name: String
        var camera: UInt32
        var rotation: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
        var translation: SIMD3<Float>
    }

    private static func readPoses(_ url: URL) throws -> [Pose] {
        var reader = try Reader(url)
        return try (0..<(try reader.read(UInt64.self))).map { _ in
            try reader.skip(4)
            let v = try (0..<7).map { _ in try reader.read(Double.self) }
            let camera = try reader.read(UInt32.self), name = try reader.readString()
            try reader.skip(24 * Int(try reader.read(UInt64.self))) // 2D observations
            let columns = simd_double3x3(simd_quatd(ix: v[1], iy: v[2], iz: v[3], r: v[0]).normalized)
            let rows = columns.transpose
            return Pose(name: name, camera: camera, rotation: (SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2])),
                        translation: SIMD3<Float>(SIMD3(v[4], v[5], v[6])))
        }
    }

    private static func readPoints(_ url: URL) throws -> [Point] {
        var reader = try Reader(url)
        return try (0..<(try reader.read(UInt64.self))).map { _ in
            try reader.skip(8)
            let p = SIMD3(try reader.read(Double.self), try reader.read(Double.self), try reader.read(Double.self))
            let color = SIMD3(try reader.read(UInt8.self), try reader.read(UInt8.self), try reader.read(UInt8.self))
            try reader.skip(8)
            try reader.skip(8 * Int(try reader.read(UInt64.self))) // Track
            return Point(position: SIMD3<Float>(p), color: color)
        }
    }
}

extension ColmapScene {
    /// Writes the three .bin files, with one camera per photo and without 2D observations.
    public static func write(views: [View], points: [Point], to folder: URL) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var cameras = Data(), images = Data(), cloud = Data()
        func put<T: BitwiseCopyable>(_ value: T, _ data: inout Data) { withUnsafeBytes(of: value) { data.append(contentsOf: $0) } }
        put(UInt64(views.count), &cameras)
        put(UInt64(views.count), &images)
        put(UInt64(points.count), &cloud)
        for (i, view) in views.enumerated() {
            let c = view.camera, id = UInt32(i + 1)
            put(id, &cameras)
            put(Int32(1), &cameras) // PINHOLE
            put(SIMD2(UInt64(c.width), UInt64(c.height)), &cameras)
            for value in [c.focal.x, c.focal.y, c.center.x, c.center.y] { put(Double(value), &cameras) }
            let q = simd_quatd(simd_double3x3(rows: [SIMD3(c.rotation.0), SIMD3(c.rotation.1), SIMD3(c.rotation.2)]))
            put(id, &images)
            for value in [q.real, q.imag.x, q.imag.y, q.imag.z] + [c.translation.x, c.translation.y, c.translation.z].map(Double.init) { put(value, &images) }
            put(id, &images)
            images.append(contentsOf: Array(view.url.lastPathComponent.utf8) + [0])
            put(UInt64(0), &images)
        }
        for (i, point) in points.enumerated() {
            put(UInt64(i + 1), &cloud)
            for k in 0..<3 { put(Double(point.position[k]), &cloud) }
            for k in 0..<3 { put(point.color[k], &cloud) }
            put(0.0, &cloud)
            put(UInt64(0), &cloud)
        }
        try cameras.write(to: folder.appending(path: "cameras.bin"))
        try images.write(to: folder.appending(path: "images.bin"))
        try cloud.write(to: folder.appending(path: "points3D.bin"))
    }
}

/// Little-endian binary reader that fails instead of running past the end.
struct Reader {
    private let data: Data
    private let path: String
    private var offset = 0

    init(_ url: URL) throws {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        path = url.path
    }

    mutating func skip(_ count: Int) throws {
        guard count >= 0, count <= data.count - offset else { throw GossamerError.scene("\(path) is truncated") }
        offset += count
    }

    mutating func read<T: BitwiseCopyable>(_ type: T.Type) throws -> T {
        let start = offset
        try skip(MemoryLayout<T>.size)
        return data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: start, as: T.self) }
    }

    mutating func readString() throws -> String {
        var bytes: [UInt8] = []
        while case let byte = try read(UInt8.self), byte != 0 { bytes.append(byte) }
        return String(decoding: bytes, as: UTF8.self)
    }
}
