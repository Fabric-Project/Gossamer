import Foundation
import simd

extension CameraRefiner
{
    /// Per track, the point most observations agree on, with only those observations. Nil if the rays are nearly parallel.
    static func triangulate(_ tracks: [Track], _ cameras: [Camera?], limit: Float) throws -> [(Track, SIMD3<Float>)?]
    {
        let chunks = min(64, tracks.count)
        return try concurrentMap(chunks) { chunk in
            var worker = Triangulator()
            return (tracks.count * chunk / chunks..<tracks.count * (chunk + 1) / chunks).map {
                worker.triangulate(tracks[$0], cameras, limit: limit)
            }
        }.flatMap { $0 }
    }

    /// Points in three or more photos tell the solver most. Points in two are left out to save time, except between photos
    /// that share few of the others: where photos are sparse, those may be all that ties two parts of the scene together.
    static func useful(_ points: [(Track, SIMD3<Float>)]) -> [(Track, SIMD3<Float>)]
    {
        let n = (points.lazy.flatMap(\.0.observations).map(\.photo).max() ?? 0) + 1
        let shared = sharedPoints(points, photoCount: n)
        return points.filter { track, _ in
            let o = track.observations
            return o.count >= 3 || shared[min(o[0].photo, o[1].photo) * n + max(o[0].photo, o[1].photo)] < 50
        }
    }

    /// How many points in three or more photos each two of them share: at the lower number times `photoCount`, plus the other
    private static func sharedPoints(_ points: [(Track, SIMD3<Float>)], photoCount n: Int) -> [Int32]
    {
        let chunks = 8
        // Nothing in here throws.
        let parts = try! concurrentMap(chunks) { chunk in
            var shared = [Int32](repeating: 0, count: n * n)
            for (track, _) in points[points.count * chunk / chunks..<points.count * (chunk + 1) / chunks] where track.observations.count >= 3
            {
                for a in track.observations
                {
                    for b in track.observations where a.photo < b.photo
                    {
                        shared[a.photo * n + b.photo] += 1
                    }
                }
            }
            return shared
        }
        return parts.dropFirst().reduce(into: parts[0]) { total, part in
            for i in total.indices
            {
                total[i] += part[i]
            }
        }
    }

    static func error(_ c: Camera, _ p: SIMD3<Float>, _ at: SIMD2<Float>) -> Float
    {
        c.project(p).map { simd_distance($0, at) } ?? .infinity
    }
}
