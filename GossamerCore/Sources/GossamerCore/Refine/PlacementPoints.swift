import Foundation
import simd

/// Known 3D points and where a photo may show them.
struct PlacementPoints
{
    private let points: [SIMD3<Double>]
    /// Relative to the principal point
    private let positions: [SIMD2<Double>]
    private let focal: SIMD2<Double>

    init(_ camera: Camera, _ points: [SIMD3<Float>], _ positions: [SIMD2<Float>])
    {
        self.points = points.map { SIMD3<Double>($0) }
        self.positions = positions.map { SIMD2<Double>($0 - camera.center) }
        focal = SIMD2<Double>(camera.focal)
    }

    /// In pixels
    func error(_ pose: CameraPose, _ index: Int) -> Double
    {
        let p = pose.rotation * points[index] + pose.translation
        return p.z > 1e-9 ? simd_distance(focal * SIMD2(p.x, p.y) / p.z, positions[index]) : .infinity
    }

    /// The points that a camera shows where the photo does
    func inliers(_ pose: CameraPose, within limit: Double) -> [Int]
    {
        points.indices.filter { error(pose, $0) < limit }
    }

    /// The camera that most points agree with, from random triples of them until a better one is unlikely.
    func guess(within limit: Double) -> (pose: CameraPose, count: Int)?
    {
        let rays = positions.map { simd_normalize(SIMD3($0 / focal, 1)) }
        var random = SeededRandom(state: 0)
        let sample = Array(points.indices.shuffled(using: &random).prefix(400)) // Enough to tell a good camera from a bad one
        var best: (pose: CameraPose, count: Int)?
        var tries = 1000
        var tried = 0
        while tried < tries
        {
            tried += 1
            let triple = (0..<3).map { _ in Int.random(in: points.indices, using: &random) }
            guard triple[0] != triple[1], triple[1] != triple[2], triple[0] != triple[2] else
            {
                continue
            }
            for pose in TrianglePose.cameras(triple.map { points[$0] }, triple.map { rays[$0] })
            {
                let count = sample.count { error(pose, $0) < limit }
                if count > best?.count ?? 0
                {
                    best = (pose, count)
                    tries = min(1000, tried + Self.triesLeft(share: Double(count) / Double(sample.count)))
                }
            }
        }
        return best
    }

    /// How many triples it takes to be nearly sure of one without a wrong match, if this share of them is right
    private static func triesLeft(share: Double) -> Int
    {
        Int(5 / -log(max(1 - share * share * share, 1e-9))) + 10
    }

    /// Moves a camera that is about right to where most points agree. Nil if they don't hold it.
    func settle(_ start: CameraPose, within limit: Double) -> CameraPose?
    {
        var pose = start
        for scale in [limit / 2, limit / 4, 1, 1]
        {
            for _ in 0..<5
            {
                guard let better = improve(pose, scale: scale, within: 3 * limit) else
                {
                    return nil
                }
                pose = better
            }
        }
        return pose
    }

    /// One step of least squares. `scale` is the error in pixels beyond which a point starts to lose influence.
    private func improve(_ pose: CameraPose, scale: Double, within limit: Double) -> CameraPose?
    {
        var equations = SixEquations()
        for index in points.indices
        {
            let p = pose.rotation * points[index] + pose.translation
            guard p.z > 1e-9 else
            {
                continue
            }
            let ray = SIMD2(p.x, p.y) / p.z
            let error = focal * ray - positions[index]
            let squared = simd_length_squared(error)
            guard squared < limit * limit else
            {
                continue
            }
            let weight = 1 / (1 + squared / (scale * scale))
            let dx = SIMD3(focal.x, 0, -focal.x * ray.x) / p.z
            let dy = SIMD3(0, focal.y, -focal.y * ray.y) / p.z
            equations.add(Self.derivatives(p, dx), error.x, weight: weight)
            equations.add(Self.derivatives(p, dy), error.y, weight: weight)
        }
        equations.damp(1e-9)
        return equations.solved().map(pose.moved)
    }

    /// By turn and shift
    private static func derivatives(_ position: SIMD3<Double>, _ slope: SIMD3<Double>) -> SIMD8<Double>
    {
        let turn = simd_cross(position, slope)
        return [turn.x, turn.y, turn.z, slope.x, slope.y, slope.z, 0, 0]
    }
}
