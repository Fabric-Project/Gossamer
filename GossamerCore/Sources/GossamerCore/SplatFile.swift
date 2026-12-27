import Foundation
import simd

extension SplatModel {
    /// Writes the .ply layout introduced by 3D Gaussian Splatting, which other viewers and tools read. They can't apply `look`, so it goes into the
    /// splats' colors. Harmonics above `degree` are left out, which readers of this layout take as 0.
    func writePLY(to url: URL, look: PPISP.Settings? = nil, degree: Int = 3) throws {
        let rests = degree * (degree + 2), after = 9 + 3 * rests
        let names = ["x", "y", "z", "nx", "ny", "nz"] + (0..<3).map { "f_dc_\($0)" } + (0..<3 * rests).map { "f_rest_\($0)" }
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
                        output[start + after + 1 + k] = from[3 + k]
                        for c in 0..<rests { output[start + 9 + k * rests + c] = harmonics[i * 45 + c * 3 + k] }
                    }
                    look?.apply(to: output.baseAddress! + start + 6, harmonics: output.baseAddress! + start + 9, count: rests)
                    output[start + after] = from[10]
                    for k in 0..<4 { output[start + after + 4 + k] = from[6 + k] }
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
    public func write(to url: URL) throws { try state.model.writePLY(to: url, look: cameras?.look, degree: min(max(options.degree, 0), 3)) }
}

extension PPISP.Settings {
    /// Changes a splat's mean color as `develop` does, and how it varies with the direction by as much as `develop` does around there.
    /// `harmonics` holds `count` values per channel.
    func apply(to mean: UnsafeMutablePointer<Float>, harmonics: UnsafeMutablePointer<Float>, count: Int = 15) {
        let unit: Float = 0.28209479, step: Float = 0.01
        let color = 0.5 + unit * SIMD3(mean[0], mean[1], mean[2]), inside = simd_clamp(color, SIMD3(repeating: step), SIMD3(repeating: 1 - step))
        var slopes = simd_float3x3()
        for c in 0..<3 {
            var d = SIMD3<Float>.zero
            d[c] = step
            slopes[c] = (develop(inside + d) - develop(inside - d)) / (2 * step)
        }
        let made = develop(inside) + slopes * (color - inside)
        for c in 0..<3 { mean[c] = (made[c] - 0.5) / unit }
        for k in 0..<count {
            let turned = slopes * SIMD3(harmonics[k], harmonics[count + k], harmonics[2 * count + k])
            for c in 0..<3 { harmonics[c * count + k] = turned[c] }
        }
    }
}
