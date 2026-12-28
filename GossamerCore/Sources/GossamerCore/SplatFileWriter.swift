import Foundation

/// Writes splats in the .ply layout introduced by 3D Gaussian Splatting, which other viewers and tools read.
///
/// Goes through the splats a piece at a time, so that saving takes little memory however many there are.
struct SplatFileWriter: @unchecked Sendable // Only reads the buffers of `model`
{
    private static let splatsPerPiece = 65_536
    private static let normalCount = 3
    private static let storedHarmonicsPerSplat = 45

    let model: SplatModel
    /// Other viewers can't apply it, so it goes into the splats' colors.
    let look: PPISP.Settings?
    /// Harmonics above this are left out, which readers take as 0.
    let degree: Int

    private var harmonicsPerColor: Int { degree * (degree + 2) }
    private var colorOffset: Int { 3 + Self.normalCount }
    private var harmonicsOffset: Int { colorOffset + 3 }
    private var opacityOffset: Int { harmonicsOffset + 3 * harmonicsPerColor }
    private var scaleOffset: Int { opacityOffset + 1 }
    private var rotationOffset: Int { scaleOffset + 3 }
    private var floatsPerSplat: Int { rotationOffset + 4 }

    /// Replaces the file at `url` only once everything is written.
    func write(to url: URL) throws
    {
        let fileManager = FileManager.default
        let folder = try fileManager.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: url, create: true)
        defer { try? fileManager.removeItem(at: folder) }

        let unfinishedFile = folder.appending(path: url.lastPathComponent)
        try Data(header.utf8).write(to: unfinishedFile)
        try appendSplats(to: unfinishedFile)
        _ = try fileManager.replaceItemAt(url, withItemAt: unfinishedFile)
    }

    private var header: String
    {
        let properties = propertyNames.map { "property float \($0)\n" }.joined()
        return "ply\nformat binary_little_endian 1.0\nelement vertex \(model.count)\n" + properties + "end_header\n"
    }

    private var propertyNames: [String]
    {
        let position = ["x", "y", "z"]
        let normal = ["nx", "ny", "nz"]
        let color = (0..<3).map { "f_dc_\($0)" }
        let harmonics = (0..<3 * harmonicsPerColor).map { "f_rest_\($0)" }
        let scale = (0..<3).map { "scale_\($0)" }
        let rotation = (0..<4).map { "rot_\($0)" }
        return position + normal + color + harmonics + ["opacity"] + scale + rotation
    }

    private func appendSplats(to file: URL) throws
    {
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        try handle.seekToEnd()

        for firstSplat in stride(from: 0, to: model.count, by: Self.splatsPerPiece)
        {
            let lastSplat = min(firstSplat + Self.splatsPerPiece, model.count)
            try autoreleasepool { try handle.write(contentsOf: records(of: firstSplat..<lastSplat)) }
        }
    }

    private func records(of splats: Range<Int>) -> Data
    {
        var data = Data(count: splats.count * floatsPerSplat * MemoryLayout<Float>.stride) // Normals stay 0.
        data.withUnsafeMutableBytes
        { bytes in
            nonisolated(unsafe) let output = bytes.bindMemory(to: Float.self).baseAddress!
            concurrentChunks(splats.count)
            { chunk in
                for index in chunk
                {
                    fillRecord(output + index * floatsPerSplat, with: splats.lowerBound + index)
                }
            }
        }
        return data
    }

    private func fillRecord(_ record: UnsafeMutablePointer<Float>, with splat: Int)
    {
        let geometry = model.geometry.contents().assumingMemoryBound(to: Float.self) + splat * Splat.floatCount
        let harmonics = model.rest.contents().assumingMemoryBound(to: Float.self) + splat * Self.storedHarmonicsPerSplat

        record.update(from: geometry, count: 3)
        (record + scaleOffset).update(from: geometry + 3, count: 3)
        (record + rotationOffset).update(from: geometry + 6, count: 4)
        record[opacityOffset] = geometry[10]
        (record + colorOffset).update(from: geometry + 11, count: 3)
        fillHarmonics(record + harmonicsOffset, from: harmonics)
        look?.apply(to: record + colorOffset, harmonics: record + harmonicsOffset, count: harmonicsPerColor)
    }

    /// The file groups harmonics by color, the model by harmonic.
    private func fillHarmonics(_ output: UnsafeMutablePointer<Float>, from harmonics: UnsafePointer<Float>)
    {
        for index in 0..<3 * harmonicsPerColor
        {
            let (color, harmonic) = index.quotientAndRemainder(dividingBy: harmonicsPerColor)
            output[index] = harmonics[harmonic * 3 + color]
        }
    }
}
