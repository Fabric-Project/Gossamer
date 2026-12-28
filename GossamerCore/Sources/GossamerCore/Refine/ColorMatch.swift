import Accelerate
import Foundation
import GossamerTracking
import simd

/// Measures how exposure and white balance differ between photos, which is where `PPISP` starts. A camera that adjusts itself between photos shows the same detail in other colors,
/// so the details that photos share tell by how much each one is off.
enum ColorMatch
{
    /// sRGB values to light and back, 0...1.
    static func light(_ v: Float) -> Float
    {
        v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
    }
    static func value(_ l: Float) -> Float
    {
        l <= 0.0031308 ? l * 12.92 : 1.055 * pow(l, 1 / 2.4) - 0.055
    }

    static func apply(_ gain: SIMD3<Float>, to color: SIMD3<Float>) -> SIMD3<Float>
    {
        func corrected(_ channel: Int) -> Float
        {
            value(adjust(light(color[channel] / 255), gain[channel])) * 255
        }
        return SIMD3(corrected(0), corrected(1), corrected(2))
    }

    /// White stays white when a photo is darkened, for it may have been any brightness.
    static func adjust(_ light: Float, _ gain: Float) -> Float
    {
        let t = min(max((light - 0.8) / 0.2, 0), 1)
        return min(light * gain + max(1 - gain, 0) * t * t * (3 - 2 * t), 1)
    }

    /// Smaller differences than this are left alone, for they are as likely the subject's as the camera's.
    private static let smallest = 0.02

    /// What to multiply each photo's red, green and blue light by so that all agree. Every value is 1 if they do already.
    /// Photos that no track shows stay as they are.
    static func gains(_ count: Int, _ tracks: [Track]) -> [SIMD3<Float>]
    {
        // Nothing in here throws.
        let logs = try! concurrentMap(3) { logGains(count, brightness(of: tracks, channel: $0)) }
        guard logs.contains(where: { $0.contains { abs($0) > smallest } }) else
        {
            return [SIMD3<Float>](repeating: .one, count: count)
        }
        return (0..<count).map { i in SIMD3((0..<3).map { Float(exp(min(max(logs[$0][i], -1.6), 1.6))) }) }
    }

    /// The logarithm of one color of every detail that at least two photos show well. Values near black or white were cut off, and no
    /// longer tell how bright the detail was.
    private static func brightness(of tracks: [Track], channel: Int) -> Details
    {
        let table = (0..<256).map { log(Double(max(light(Float($0) / 255), 1e-4))) }
        var details = Details()
        for track in tracks
        {
            for observation in track.observations where (20...225).contains(observation.color[channel])
            {
                details.samples.append(Sample(photo: observation.photo, value: table[Int(observation.color[channel])]))
            }
            details.finishDetail()
        }
        return details
    }

    private static func logGains(_ count: Int, _ details: Details) -> [Double]
    {
        var logs = [Double](repeating: 0, count: count)
        guard details.count > 0 else
        {
            return logs
        }
        for round in 0..<6
        {
            // Doubts details whose color really changes with the direction, such as reflections
            var equations = equations(count, details, logs, scale: round == 0 ? 1.0 : 0.15)
            if solveSymmetric(&equations.matrix, &equations.vector, count)
            {
                logs = equations.vector
            }
        }
        return logs
    }

    /// Least squares equations for the gains with which every detail is equally bright in all photos
    private static func equations(_ count: Int, _ details: Details, _ logs: [Double], scale: Double) -> Equations
    {
        let chunks = 8
        // Nothing in here throws.
        let parts = try! concurrentMap(chunks) { chunk in
            var part = Equations(count: count)
            part.add(details, details.count * chunk / chunks..<details.count * (chunk + 1) / chunks, logs, scale: scale)
            return part
        }
        var sum = Equations(count: count)
        for i in 0..<count
        {
            sum.matrix[i * count + i] = 2 // Holds the overall brightness, which nothing else does
        }
        for part in parts
        {
            vDSP.add(sum.matrix, part.matrix, result: &sum.matrix)
            vDSP.add(sum.vector, part.vector, result: &sum.vector)
        }
        return sum
    }
}
