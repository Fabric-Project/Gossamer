import Foundation
import simd

/// Writes COLMAP's three .bin files, without 2D observations. Photos of the same lens share a camera.
struct ColmapSceneWriter
{
    let shots: [KnownCameras.Shot]
    let points: [KnownCameras.Point]

    /// Each lens once, and which one each photo has
    private var lenses: (all: [KnownLens], ofShot: [Int])
    {
        var all: [KnownLens] = []
        var numbers: [KnownLens: Int] = [:]
        let ofShot = shots.map { shot in
            if let known = numbers[shot.lens]
            {
                return known
            }
            all.append(shot.lens)
            numbers[shot.lens] = all.count - 1
            return all.count - 1
        }
        return (all, ofShot)
    }

    func write(to folder: URL) throws
    {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try lensData().write(to: folder.appending(path: "cameras.bin"))
        try poseData().write(to: folder.appending(path: "images.bin"))
        try pointData().write(to: folder.appending(path: "points3D.bin"))
    }

    private func lensData() -> Data
    {
        let lenses = lenses.all
        var data = Data()
        data.append(bytesOf: UInt64(lenses.count))
        for (index, lens) in lenses.enumerated()
        {
            appendLens(lens, id: UInt32(index + 1), to: &data)
        }
        return data
    }

    /// Other tools know PINHOLE best.
    private func appendLens(_ lens: KnownLens, id: UInt32, to data: inout Data)
    {
        let isStraight = lens.radial[0] == 0 && lens.radial[1] == 0
        data.append(bytesOf: id)
        data.append(bytesOf: (isStraight ? ColmapLensModel.pinhole : .openCV).rawValue)
        data.append(bytesOf: UInt64(lens.width))
        data.append(bytesOf: UInt64(lens.height))
        data.append(bytesOf: lens.focal)
        data.append(bytesOf: lens.center)
        if !isStraight
        {
            data.append(bytesOf: SIMD4(lens.radial[0], lens.radial[1], lens.tangential.x, lens.tangential.y))
        }
    }

    private func poseData() -> Data
    {
        let lensOfShot = lenses.ofShot
        var data = Data()
        data.append(bytesOf: UInt64(shots.count))
        for (index, shot) in shots.enumerated()
        {
            appendPose(shot, id: UInt32(index + 1), lens: UInt32(lensOfShot[index] + 1), to: &data)
        }
        return data
    }

    private func appendPose(_ shot: KnownCameras.Shot, id: UInt32, lens: UInt32, to data: inout Data)
    {
        let rotation = simd_quatd(shot.rotation)
        data.append(bytesOf: id)
        data.append(bytesOf: rotation.real)
        appendVector(rotation.imag, to: &data)
        appendVector(shot.translation, to: &data)
        data.append(bytesOf: lens)
        data.append(contentsOf: Array(shot.name.utf8) + [0])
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

    private func appendPoint(_ point: KnownCameras.Point, id: UInt64, to data: inout Data)
    {
        data.append(bytesOf: id)
        appendVector(point.position, to: &data)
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
