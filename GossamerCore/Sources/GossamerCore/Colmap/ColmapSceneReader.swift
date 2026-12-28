import Foundation
import simd

/// Reads COLMAP's three .bin files.
struct ColmapSceneReader
{
    let folder: URL

    /// All posed photos, sorted by name. `imageFolder` may hold smaller versions than COLMAP saw.
    func readViews(imageFolder: URL) throws -> [ColmapScene.View]
    {
        let lenses = try readLenses()
        let poses = try readPoses().sorted { $0.sortingName < $1.sortingName }
        return try poses.map { pose in
            guard let lens = lenses[pose.lensID] else
            {
                throw GossamerError.scene("\(pose.name): unknown camera \(pose.lensID)")
            }
            return try view(pose, lens, url: imageFolder.appending(path: pose.name))
        }
    }

    /// InstantGS uses only the field of view, and centers the principal point.
    private func view(_ pose: ColmapPose, _ lens: ColmapLens, url: URL) throws -> ColmapScene.View
    {
        let photo = try PhotoInfo(url)
        let size = SIMD2(Double(photo.width), Double(photo.height))
        let camera = Camera(
            rotation: pose.rotation, translation: pose.translation, focal: SIMD2<Float>(lens.focal * size / lens.size),
            center: SIMD2<Float>(size / 2), width: photo.width, height: photo.height)
        return ColmapScene.View(url: url, camera: camera)
    }

    // MARK: Lenses

    private func readLenses() throws -> [UInt32: ColmapLens]
    {
        let url = folder.appending(path: "cameras.bin")
        var reader = try BinaryReader(url)
        var lenses: [UInt32: ColmapLens] = [:]
        for _ in 0..<(try reader.read(UInt64.self))
        {
            let id = try reader.read(UInt32.self)
            lenses[id] = try readLens(&reader, in: url)
        }
        return lenses
    }

    private func readLens(_ reader: inout BinaryReader, in url: URL) throws -> ColmapLens
    {
        let model = try reader.read(Int32.self)
        let width = Double(try reader.read(UInt64.self))
        let height = Double(try reader.read(UInt64.self))
        let focal = try readFocalLength(&reader, model: model, in: url)
        try reader.skip(2 * MemoryLayout<Double>.size) // Principal point
        return ColmapLens(focal: focal, size: SIMD2(width, height))
    }

    private func readFocalLength(_ reader: inout BinaryReader, model: Int32, in url: URL) throws -> SIMD2<Double>
    {
        let horizontal = try reader.read(Double.self)
        switch model
        {
        case ColmapLensModel.simplePinhole.rawValue:
            return SIMD2(horizontal, horizontal)
        case ColmapLensModel.pinhole.rawValue:
            return SIMD2(horizontal, try reader.read(Double.self))
        default:
            throw GossamerError.scene("\(url.path): camera model \(model) has lens distortion; undistort the photos first")
        }
    }

    // MARK: Poses

    private func readPoses() throws -> [ColmapPose]
    {
        var reader = try BinaryReader(folder.appending(path: "images.bin"))
        let count = try reader.read(UInt64.self)
        return try (0..<count).map { _ in try readPose(&reader) }
    }

    private func readPose(_ reader: inout BinaryReader) throws -> ColmapPose
    {
        try reader.skip(MemoryLayout<UInt32>.size) // Photo ID
        let real = try reader.read(Double.self)
        let imaginary = try readVector(&reader)
        let translation = try readVector(&reader)
        let lensID = try reader.read(UInt32.self)
        let name = try reader.readString()
        let observationCount = Int(try reader.read(UInt64.self))
        try reader.skip(24 * observationCount)

        let rows = simd_double3x3(simd_quatd(real: real, imag: imaginary).normalized).transpose
        return ColmapPose(
            name: name, lensID: lensID, rotation: (SIMD3(rows[0]), SIMD3(rows[1]), SIMD3(rows[2])),
            translation: SIMD3<Float>(translation))
    }

    // MARK: Points

    func readPoints() throws -> [ColmapScene.Point]
    {
        var reader = try BinaryReader(folder.appending(path: "points3D.bin"))
        let count = try reader.read(UInt64.self)
        return try (0..<count).map { _ in try readPoint(&reader) }
    }

    private func readPoint(_ reader: inout BinaryReader) throws -> ColmapScene.Point
    {
        try reader.skip(MemoryLayout<UInt64>.size) // Point ID
        let position = try readVector(&reader)
        let color = SIMD3(try reader.read(UInt8.self), try reader.read(UInt8.self), try reader.read(UInt8.self))
        try reader.skip(MemoryLayout<Double>.size) // Error
        let trackLength = Int(try reader.read(UInt64.self))
        try reader.skip(8 * trackLength)
        return ColmapScene.Point(position: SIMD3<Float>(position), color: color)
    }

    private func readVector(_ reader: inout BinaryReader) throws -> SIMD3<Double>
    {
        SIMD3(try reader.read(Double.self), try reader.read(Double.self), try reader.read(Double.self))
    }
}
