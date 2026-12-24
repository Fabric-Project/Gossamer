import Foundation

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
