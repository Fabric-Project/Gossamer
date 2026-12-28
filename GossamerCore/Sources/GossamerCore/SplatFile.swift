import Foundation
import simd

extension SplatModel {
    /// See `SplatFileWriter`.
    func writePLY(to url: URL, look: PPISP.Settings? = nil, degree: Int = 3) throws {
        try SplatFileWriter(model: self, look: look, degree: degree).write(to: url)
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
