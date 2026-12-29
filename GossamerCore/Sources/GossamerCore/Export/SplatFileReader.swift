import Foundation

/// Reads splats from a .ply file as `SplatFileWriter` writes it: little-endian floats, whose names say what they are.
struct SplatFileReader
{
    private static let headerEnd = Data("end_header\n".utf8)
    private static let longestHeader = 65_536
    private static let geometryNames =
        ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"]

    let count: Int
    /// The highest degree of the harmonics
    let degree: Int
    private let data: Data
    private let start: Int
    private let floatsPerSplat: Int
    /// Where in a record each float of `Splat` is
    private let geometryColumns: [Int]
    /// Where each harmonic is, by harmonic and then color, as the model has them
    private let harmonicColumns: [Int]

    init(url: URL) throws
    {
        let damaged = GossamerError.scene("\(url.lastPathComponent) is not a splat that Gossamer can read")
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard let end = data.prefix(Self.longestHeader).range(of: Self.headerEnd)?.upperBound else
        {
            throw damaged
        }
        let lines = String(decoding: data[..<end], as: UTF8.self).split(separator: "\n")
        guard lines.starts(with: ["ply", "format binary_little_endian 1.0"]), let count = Self.count(lines), count > 0 else
        {
            throw damaged
        }
        let properties = lines.filter { $0.hasPrefix("property ") }
        let names = properties.filter { $0.hasPrefix("property float ") }.map { String($0.dropFirst(15)) }
        let columns = Dictionary(zip(names, names.indices), uniquingKeysWith: { first, _ in first })
        let harmonics = names.filter { $0.hasPrefix("f_rest_") }.count
        let geometry = Self.geometryNames.compactMap { columns[$0] }
        let recordBytes = names.count * MemoryLayout<Float>.stride
        guard names.count == properties.count, geometry.count == Splat.floatCount,
            let degree = (0...3).first(where: { 3 * $0 * ($0 + 2) == harmonics }),
            (data.count - end) / recordBytes == count, (data.count - end) % recordBytes == 0
        else
        {
            throw damaged
        }
        let perColor = harmonics / 3
        let harmonicColumns = (0..<harmonics).compactMap { columns["f_rest_\($0 % 3 * perColor + $0 / 3)"] }
        guard harmonicColumns.count == harmonics else
        {
            throw damaged
        }
        self.data = data
        self.count = count
        self.degree = degree
        self.harmonicColumns = harmonicColumns
        start = end
        floatsPerSplat = names.count
        geometryColumns = geometry
    }

    /// Nil if the file has anything but splats.
    private static func count(_ lines: [Substring]) -> Int?
    {
        let elements = lines.filter { $0.hasPrefix("element ") }
        guard elements.count == 1, elements[0].hasPrefix("element vertex ") else
        {
            return nil
        }
        return Int(elements[0].dropFirst(15))
    }

    /// `Splat.floatCount` floats for each splat
    func geometry() -> [Float]
    {
        floats(at: geometryColumns, perSplat: Splat.floatCount)
    }

    /// `SplatModel.restCount` floats for each splat. Harmonics that the file leaves out are 0.
    func harmonics() -> [Float]
    {
        floats(at: harmonicColumns, perSplat: SplatModel.restCount)
    }

    private func floats(at columns: [Int], perSplat: Int) -> [Float]
    {
        var result = [Float](repeating: 0, count: count * perSplat)
        let recordBytes = floatsPerSplat * MemoryLayout<Float>.stride
        let offsets = columns.map { $0 * MemoryLayout<Float>.stride }
        data.withUnsafeBytes { bytes in
            result.withUnsafeMutableBufferPointer { output in
                nonisolated(unsafe) let output = output.baseAddress!
                nonisolated(unsafe) let records = bytes.baseAddress! + start
                concurrentChunks(count) { chunk in
                    for splat in chunk
                    {
                        let record = records + splat * recordBytes
                        for (index, offset) in offsets.enumerated()
                        {
                            output[splat * perSplat + index] = record.loadUnaligned(fromByteOffset: offset, as: Float.self)
                        }
                    }
                }
            }
        }
        return result
    }
}
