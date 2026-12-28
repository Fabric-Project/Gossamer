import Foundation
import simd

/// How far estimated cameras are from reference ones, once position, rotation and scale of the whole set are aligned.
public struct PoseComparison: Sendable, CustomStringConvertible
{
    /// Moves the estimated cameras onto the reference.
    public let alignment: Similarity
    /// Degrees per camera.
    public let rotationErrors: [Float]
    /// Per camera, as a fraction of the reference cameras' largest distance from their mean.
    public let positionErrors: [Float]
    /// The usual summary for pose networks: over all pairs of cameras, the share whose relative rotation and direction of
    /// travel are both within a threshold, averaged over thresholds of 1 to 30 degrees.
    public let auc30: Float
    /// Median of estimated over reference focal length.
    public let focalRatio: Float

    public init(estimated: [Camera], reference: [Camera])
    {
        precondition(estimated.count == reference.count && estimated.count > 1)
        alignment = Similarity(moving: estimated.map(\.position), onto: reference.map(\.position))
        let aligned = estimated.map(alignment.applied(to:))
        func matrix(_ c: Camera) -> simd_float3x3
        {
            simd_float3x3(rows: [c.rotation.0, c.rotation.1, c.rotation.2])
        }
        func degrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float
        { // Exact for small angles, unlike the arc cosine of the trace
            let d = simd_quatf(a * b.transpose)
            return 2 * atan2(simd_length(d.imag), abs(d.real)) * 180 / .pi
        }
        rotationErrors = zip(aligned, reference).map { degrees(matrix($0), matrix($1)) }
        let mean = reference.map(\.position).reduce(.zero, +) / Float(reference.count)
        let radius = reference.map { simd_distance($0.position, mean) }.max()!
        positionErrors = zip(aligned, reference).map { simd_distance($0.position, $1.position) / radius }

        var histogram = [Int](repeating: 0, count: 31)
        var pairs = 0
        for i in estimated.indices
        {
            for j in estimated.indices where j > i
            {
                func relative(_ set: [Camera]) -> (simd_float3x3, SIMD3<Float>)
                {
                    let r = matrix(set[j]) * matrix(set[i]).transpose
                    return (r, set[j].translation - r * set[i].translation)
                }
                let (ra, ta) = relative(estimated)
                let (rb, tb) = relative(reference)
                let travel = atan2(simd_length(simd_cross(ta, tb)), simd_dot(ta, tb)) * 180 / .pi
                histogram[min(Int(max(degrees(ra, rb), travel)), 30)] += 1
                pairs += 1
            }
        }
        var within = 0
        var sum = 0
        for bin in 0..<30
        {
            within += histogram[bin]
            sum += within
        }
        auc30 = Float(sum) / Float(30 * pairs)
        focalRatio = Self.median(zip(estimated, reference).map { $0.focal.x / $1.focal.x })
    }

    public static func median(_ values: [Float]) -> Float
    {
        values.sorted()[values.count / 2]
    }

    public var description: String
    {
        String(
            format: "AUC@30 %.3f, rotation median %.2f max %.2f deg, position median %.2f%% max %.2f%% of the radius, focal x%.3f", auc30,
            Self.median(rotationErrors), rotationErrors.max()!, Self.median(positionErrors) * 100, positionErrors.max()! * 100, focalRatio)
    }
}
