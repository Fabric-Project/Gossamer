import Foundation
import Metal

extension SplatModel {
    /// Writes the .ply layout introduced by 3D Gaussian Splatting, which other viewers and tools read.
    func writePLY(to url: URL) throws {
        let names = ["x", "y", "z", "nx", "ny", "nz"] + (0..<3).map { "f_dc_\($0)" } + (0..<45).map { "f_rest_\($0)" }
            + ["opacity"] + (0..<3).map { "scale_\($0)" } + (0..<4).map { "rot_\($0)" }
        let header = "ply\nformat binary_little_endian 1.0\nelement vertex \(count)\n"
            + names.map { "property float \($0)\n" }.joined() + "end_header\n"
        nonisolated(unsafe) let splats = geometry.contents().assumingMemoryBound(to: Float.self)
        nonisolated(unsafe) let harmonics = rest.contents().assumingMemoryBound(to: Float.self)
        var records = [Float](repeating: 0, count: count * names.count) // Normals stay 0.
        records.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let output = buffer
            concurrentChunks(count) { range in
                for i in range {
                    let from = splats + i * Splat.floatCount, start = i * names.count
                    for k in 0..<3 {
                        output[start + k] = from[k]
                        output[start + 6 + k] = from[11 + k]
                        output[start + 55 + k] = from[3 + k]
                        for c in 0..<15 { output[start + 9 + k * 15 + c] = harmonics[i * 45 + c * 3 + k] }
                    }
                    output[start + 54] = from[10]
                    for k in 0..<4 { output[start + 58 + k] = from[6 + k] }
                }
            }
        }
        var data = Data(header.utf8)
        records.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: url, options: .atomic)
    }
}

extension Trainer {
    /// Saves the splats as a .ply file.
    public func write(to url: URL) throws { try state.model.writePLY(to: url) }
}

extension SplatModel {
    /// Reads a .ply as 3DGS trainers write it, with properties in any order and up to degree 3 harmonics.
    /// `dropped` counts splats with a position, rotation or color that is not a number.
    static func read(ply url: URL, device: MTLDevice) throws -> (model: SplatModel, dropped: Int) {
        func fail(_ reason: String) -> GossamerError { .scene("\(url.lastPathComponent): \(reason)") }
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.starts(with: Data("ply".utf8)), let end = data.range(of: Data("end_header".utf8), in: 0..<min(data.count, 1 << 16)),
              let newline = data[end.upperBound...].firstIndex(of: 10) else { throw fail("not a .ply file; export the splat as a standard .ply") }
        let lines = String(decoding: data[..<end.lowerBound], as: UTF8.self).split(whereSeparator: \.isNewline).map { $0.split(separator: " ") }
        guard lines.contains(["format", "binary_little_endian", "1.0"]) else { throw fail("only binary little-endian .ply files can be read") }
        guard let first = lines.firstIndex(where: { $0.first == "element" }), lines[first].count == 3, lines[first][1] == "vertex",
              let count = Int(lines[first][2]), count > 0 else { throw fail("has no splats, or is compressed; export an uncompressed .ply") }

        let sizes: [Substring: Int] = ["float": 4, "float32": 4, "double": 8, "float64": 8, "char": 1, "uchar": 1, "int8": 1, "uint8": 1,
                                       "short": 2, "ushort": 2, "int16": 2, "uint16": 2, "int": 4, "uint": 4, "int32": 4, "uint32": 4]
        var offsets: [Substring: Int] = [:], stride = 0
        for line in lines[(first + 1)...] {
            if line.first == "element" { break }
            guard line.first == "property" else { continue }
            guard line.count == 3, let size = sizes[line[1]] else { throw fail("has a property that cannot be read") }
            if line[1] == "float" || line[1] == "float32" { offsets[line[2]] = stride }
            stride += size
        }
        func columns(_ names: [String]) throws -> [Int] {
            try names.map { name in
                guard let offset = offsets[Substring(name)] else { throw fail("has no \(name); is it a splat in the standard 3DGS layout?") }
                return offset
            }
        }
        let geometry = try columns(["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity",
                                    "f_dc_0", "f_dc_1", "f_dc_2"])
        let restNames = offsets.keys.filter { $0.hasPrefix("f_rest_") }.count
        guard [0, 9, 24, 45].contains(restNames) else { throw fail("has \(restNames) harmonics values; 0, 9, 24 or 45 are known") }
        let harmonics = try columns((0..<restNames).map { "f_rest_\($0)" }), perColor = restNames / 3
        let start = newline + 1, width = stride
        guard (data.count - start) / width >= count else { throw fail("is truncated") }

        var splats = [Float](repeating: 0, count: count * Splat.floatCount), rest = [Float](repeating: 0, count: count * restCount)
        var valid = [Bool](repeating: false, count: count)
        data.withUnsafeBytes { bytes in
            splats.withUnsafeMutableBufferPointer { splats in
                rest.withUnsafeMutableBufferPointer { rest in
                    valid.withUnsafeMutableBufferPointer { valid in
                        nonisolated(unsafe) let (bytes, splats, rest, valid) = (bytes, splats, rest, valid)
                        concurrentChunks(count) { range in
                            for i in range {
                                let from = start + i * width, to = i * Splat.floatCount
                                for k in 0..<Splat.floatCount {
                                    var value = bytes.loadUnaligned(fromByteOffset: from + geometry[k], as: Float.self)
                                    // Flat or fully opaque splats may be stored as infinities.
                                    if 3...5 ~= k || k == 10, !value.isNaN { value = min(max(value, -40), 40) }
                                    splats[to + k] = value
                                }
                                for k in 0..<harmonics.count {
                                    rest[i * restCount + k % perColor * 3 + k / perColor] = bytes.loadUnaligned(fromByteOffset: from + harmonics[k], as: Float.self)
                                }
                                let turn = (6..<10).reduce(Float(0)) { $0 + splats[to + $1] * splats[to + $1] }
                                valid[i] = turn > 0 && (0..<Splat.floatCount).allSatisfy { splats[to + $0].isFinite }
                                    && (0..<restCount).allSatisfy { rest[i * restCount + $0].isFinite }
                            }
                        }
                    }
                }
            }
        }
        let kept = valid.indices.filter { valid[$0] }
        guard !kept.isEmpty else { throw fail("has no usable splats") }
        if kept.count < count {
            splats = kept.flatMap { splats[$0 * Splat.floatCount..<($0 + 1) * Splat.floatCount] }
            rest = kept.flatMap { rest[$0 * restCount..<($0 + 1) * restCount] }
        }
        return (try SplatModel(device: device, geometry: splats, rest: rest), count - kept.count)
    }
}
