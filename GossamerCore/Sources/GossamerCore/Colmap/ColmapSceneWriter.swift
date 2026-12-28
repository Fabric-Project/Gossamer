import Foundation
import simd

/// Writes COLMAP's three .bin files, with one camera per photo and without 2D observations.
struct ColmapSceneWriter
{
    let views: [ColmapScene.View]
    let points: [ColmapScene.Point]

    func write(to folder: URL) throws
    {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try lensData().write(to: folder.appending(path: "cameras.bin"))
        try poseData().write(to: folder.appending(path: "images.bin"))
        try pointData().write(to: folder.appending(path: "points3D.bin"))
    }

    private func lensData() -> Data
    {
        var data = Data()
        data.append(bytesOf: UInt64(views.count))
        for (index, view) in views.enumerated()
        {
            appendLens(view.camera, id: UInt32(index + 1), to: &data)
        }
        return data
    }

    private func appendLens(_ camera: Camera, id: UInt32, to data: inout Data)
    {
        data.append(bytesOf: id)
        data.append(bytesOf: ColmapLensModel.pinhole.rawValue)
        data.append(bytesOf: UInt64(camera.width))
        data.append(bytesOf: UInt64(camera.height))
        data.append(bytesOf: SIMD2<Double>(camera.focal))
        data.append(bytesOf: SIMD2<Double>(camera.center))
    }

    private func poseData() -> Data
    {
        var data = Data()
        data.append(bytesOf: UInt64(views.count))
        for (index, view) in views.enumerated()
        {
            appendPose(view, id: UInt32(index + 1), to: &data)
        }
        return data
    }

    private func appendPose(_ view: ColmapScene.View, id: UInt32, to data: inout Data)
    {
        let rows = view.camera.rotation
        let rotation = simd_quatd(simd_double3x3(rows: [SIMD3(rows.0), SIMD3(rows.1), SIMD3(rows.2)]))

        data.append(bytesOf: id)
        data.append(bytesOf: rotation.real)
        appendVector(rotation.imag, to: &data)
        appendVector(SIMD3<Double>(view.camera.translation), to: &data)
        data.append(bytesOf: id) // Each photo has a lens of its own.
        data.append(contentsOf: Array(view.url.lastPathComponent.utf8) + [0])
        data.append(bytesOf: UInt64(0)) // Observations
    }

    private func pointData() -> Data
    {
        var data = Data()
        data.append(bytesOf: UInt64(points.count))
        for (index, point) in points.enumerated()
        {
            appendPoint(point, id: UInt64(index + 1), to: &data)
        }
        return data
    }

    private func appendPoint(_ point: ColmapScene.Point, id: UInt64, to data: inout Data)
    {
        data.append(bytesOf: id)
        appendVector(SIMD3<Double>(point.position), to: &data)
        data.append(contentsOf: [point.color.x, point.color.y, point.color.z])
        data.append(bytesOf: 0.0) // Error
        data.append(bytesOf: UInt64(0)) // Track length
    }

    /// Without the fourth number that a `SIMD3` takes up in memory
    private func appendVector(_ vector: SIMD3<Double>, to data: inout Data)
    {
        data.append(bytesOf: vector.x)
        data.append(bytesOf: vector.y)
        data.append(bytesOf: vector.z)
    }
}
