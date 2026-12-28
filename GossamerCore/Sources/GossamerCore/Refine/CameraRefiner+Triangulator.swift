import Foundation
import Metal
import simd

extension CameraRefiner
{
    /// Reuses its memory from one track to the next. There are so many that asking for it anew would take most of the time.
    struct Triangulator
    {
        private var rays: [SIMD3<Float>] = [], origins: [SIMD3<Float>] = [], weights: [Double] = []
        private var some: [Int] = [], agree: [Int] = [], best: [Int] = [], pairs: [(Float, Int, Int)] = []

        mutating func triangulate(_ track: Track, _ cameras: [Camera?], limit: Float) -> (Track, SIMD3<Float>)?
        {
            let all = track.observations
            collectRays(all, cameras)
            best.removeAll(keepingCapacity: true)
            some.removeAll(keepingCapacity: true)
            some.append(contentsOf: all.indices)
            if let point = fit(some)
            {
                Self.collect(&best, seeing: point, all, cameras, limit)
            }
            if best.count < all.count
            {
                tryPairs(all, cameras, limit)
            }
            guard best.count >= 2, let point = fit(best) else
            {
                return nil
            }
            Self.collect(&agree, seeing: point, all, cameras, limit)
            guard agree.count >= 2, isSeenFromApart(point) else
            {
                return nil
            }
            return (agree.count == all.count ? track : Track(observations: agree.map { all[$0] }), point)
        }

        private mutating func collectRays(_ observations: [Track.Observation], _ cameras: [Camera?])
        {
            rays.removeAll(keepingCapacity: true)
            origins.removeAll(keepingCapacity: true)
            for observation in observations
            {
                let camera = cameras[observation.photo]!
                let d = SIMD3((observation.position - camera.center) / camera.focal, 1)
                rays.append(simd_normalize(camera.rotation.0 * d.x + camera.rotation.1 * d.y + camera.rotation.2 * d.z))
                origins.append(camera.position)
            }
        }

        /// Fills `agree` with the observations near where `point` projects.
        private static func collect(
            _ agree: inout [Int], seeing point: SIMD3<Float>, _ all: [Track.Observation], _ cameras: [Camera?], _ limit: Float
        )
        {
            agree.removeAll(keepingCapacity: true)
            for (i, observation) in all.enumerated() where error(cameras[observation.photo]!, point, observation.position) < limit
            {
                agree.append(i)
            }
        }

        /// When something is off, up to 20 pairs of rays, widest angles first. The point that most observations agree with wins.
        private mutating func tryPairs(_ all: [Track.Observation], _ cameras: [Camera?], _ limit: Float)
        {
            pairs.removeAll(keepingCapacity: true)
            for i in all.indices
            {
                for j in all.indices where j > i
                {
                    pairs.append((simd_dot(rays[i], rays[j]), i, j))
                }
            }
            pairs.sort { $0.0 < $1.0 }
            let count = min(pairs.count, 20)
            for k in 0..<count
            {
                let (_, i, j) = pairs[k * pairs.count / count]
                some.removeAll(keepingCapacity: true)
                some.append(i)
                some.append(j)
                guard let point = fit(some) else
                {
                    continue
                }
                Self.collect(&agree, seeing: point, all, cameras, limit)
                if agree.count > best.count
                {
                    swap(&agree, &best)
                }
            }
        }

        /// Whether two of the cameras that agree see the point from directions that differ enough
        private func isSeenFromApart(_ point: SIMD3<Float>) -> Bool
        {
            let smallest = cos(smallestAngle)
            return agree.contains { i in
                agree.contains { simd_dot(simd_normalize(point - origins[i]), simd_normalize(point - origins[$0])) < smallest }
            }
        }

        /// Closest point to the rays. Distant cameras count less.
        private mutating func fit(_ used: [Int]) -> SIMD3<Float>?
        {
            var x = SIMD3<Double>.zero
            weights.removeAll(keepingCapacity: true)
            for _ in used
            {
                weights.append(1)
            }
            for _ in 0..<2
            {
                var m = simd_double3x3(0)
                var v = SIMD3<Double>.zero
                for (w, i) in zip(weights, used)
                {
                    let d = SIMD3<Double>(rays[i])
                    let o = SIMD3<Double>(origins[i])
                    let across = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
                    m += w * across
                    v += w * (across * o)
                }
                guard abs(m.determinant) > 1e-12 * pow(m[0][0] + m[1][1] + m[2][2], 3) else
                {
                    return nil
                }
                x = m.inverse * v
                for (k, i) in used.enumerated()
                {
                    weights[k] = 1 / max(simd_distance_squared(x, SIMD3<Double>(origins[i])), 1e-12)
                }
            }
            return SIMD3<Float>(x)
        }
    }
}
