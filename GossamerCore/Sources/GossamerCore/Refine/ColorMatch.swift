import Foundation
import GossamerTracking
import simd

/// Measures how exposure and white balance differ between photos, which is where `PPISP` starts. A camera that adjusts itself between photos shows the same detail in other colors,
/// so the details that photos share tell by how much each one is off.
enum ColorMatch {
    /// sRGB values to light and back, 0...1.
    static func light(_ v: Float) -> Float { v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
    static func value(_ l: Float) -> Float { l <= 0.0031308 ? l * 12.92 : 1.055 * pow(l, 1 / 2.4) - 0.055 }

    static func apply(_ gain: SIMD3<Float>, to color: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3((0..<3).map { value(adjust(light(color[$0] / 255), gain[$0])) * 255 })
    }

    /// White stays white when a photo is darkened, for it may have been any brightness.
    static func adjust(_ light: Float, _ gain: Float) -> Float {
        let t = min(max((light - 0.8) / 0.2, 0), 1)
        return min(light * gain + max(1 - gain, 0) * t * t * (3 - 2 * t), 1)
    }

    /// Smaller differences than this are left alone, for they are as likely the subject's as the camera's.
    private static let smallest = 0.02

    /// What to multiply each photo's red, green and blue light by so that all agree. Every value is 1 if they do already.
    /// Photos that no track shows stay as they are.
    static func gains(_ count: Int, _ tracks: [Track]) -> [SIMD3<Float>] {
        var logs = [[Double]](repeating: [Double](repeating: 0, count: count), count: 3)
        let table = (0..<256).map { log(Double(max(light(Float($0) / 255), 1e-4))) }
        for c in 0..<3 {
            // Values near black or white were cut off, and no longer tell how bright the detail was.
            let seen = tracks.map { t in t.observations.compactMap { o -> (photo: Int, value: Double)? in
                (20...225).contains(o.color[c]) ? (o.photo, table[Int(o.color[c])]) : nil
            } }.filter { $0.count >= 2 }
            guard !seen.isEmpty else { continue }
            for round in 0..<6 { // Doubts details whose color really changes with the direction, such as reflections
                let scale = round == 0 ? 1.0 : 0.15, now = logs[c]
                var a = [Double](repeating: 0, count: count * count), b = [Double](repeating: 0, count: count)
                for i in 0..<count { a[i * count + i] = 2 } // Holds the overall brightness, which nothing else does
                for list in seen {
                    let values = list.map { $0.value + now[$0.photo] }, middle = values.sorted()[values.count / 2]
                    let weights = values.map { 1 / (1 + pow(($0 - middle) / scale, 2)) }, total = weights.reduce(0, +)
                    let mean = zip(weights, list).map { $0 * $1.value }.reduce(0, +) / total
                    for (i, w) in zip(list, weights) {
                        b[i.photo] += w * (mean - i.value)
                        a[i.photo * count + i.photo] += w
                        for (j, v) in zip(list, weights) { a[i.photo * count + j.photo] -= w * v / total }
                    }
                }
                if solveSymmetric(&a, &b, count) { logs[c] = b }
            }
        }
        guard logs.contains(where: { $0.contains { abs($0) > smallest } }) else { return [SIMD3<Float>](repeating: .one, count: count) }
        return (0..<count).map { i in SIMD3((0..<3).map { Float(exp(min(max(logs[$0][i], -1.6), 1.6))) }) }
    }
}
