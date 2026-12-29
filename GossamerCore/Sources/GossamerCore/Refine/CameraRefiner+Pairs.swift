import Foundation
import simd

extension CameraRefiner
{
    /// Pairs each photo with the ones whose embeddings point in the most similar direction. Photos in `core`, which start
    /// with a camera, are also paired with the most similar ones among themselves. Those with the same number in `apart` never are.
    /// If `videos` numbers the video that each is from, each also gets its `bridges` best ones of every other video. Else frames of a wide lens may only
    /// find each other alike, and nothing would tell where that lens was.
    public static func similar(
        _ embeddings: [[Float]], core: [Int] = [], neighbors: Int = 24, apart: [Int?]? = nil, videos: [Int]? = nil, bridges: Int = 3
    ) -> [(Int, Int)]
    {
        let unit = embeddings.map { e -> [Float] in
            let length = e.reduce(0) { $0 + $1 * $1 }.squareRoot()
            return e.map { $0 / length }
        }
        let n = unit.count
        let inCore = Set(core)
        let chosen = try! concurrentMap(n) { i -> [Int] in
            let scores = (0..<n).map { j -> Float in
                var sum: Float = 0
                for k in unit[i].indices
                {
                    sum += unit[i][k] * unit[j][k]
                }
                return sum
            }
            let ranked = (0..<n).filter { $0 != i && (apart?[i] == nil || apart![i] != apart![$0]) }.sorted { scores[$0] > scores[$1] }
            let others = videos.map { videos in
                Set(videos).subtracting([videos[i]]).flatMap { video in ranked.filter { videos[$0] == video }.prefix(bridges) }
            }
            return Array(ranked.prefix(neighbors)) + (inCore.contains(i) ? ranked.filter(inCore.contains).prefix(neighbors) : [])
                + (others ?? [])
        }
        return pairs(chosen)
    }

    /// Pairs of photos that look at the same points from similar directions: each photo's best matches, and some with more
    /// distance between the cameras, which hold the scene together. The points may leave out the background, so photos
    /// without enough partners also get those that look in the most similar direction.
    static func overlapping(_ cameras: [Camera], _ points: [SIMD3<Float>], neighbors: Int) -> [(Int, Int)]
    {
        var random = SeededRandom(state: 0)
        let sample = Array(points.shuffled(using: &random).prefix(3000))
        // Unit vectors from the point to each camera that has it in view.
        let rays = cameras.map { camera in
            sample.map { p -> SIMD3<Float>? in
                let at = camera.project(p)
                guard let at, at.x > 0, at.y > 0, at.x < Float(camera.width), at.y < Float(camera.height) else
                {
                    return nil
                }
                return simd_normalize(camera.position - p)
            }
        }
        let n = cameras.count
        let smallest = cos(Float(40) * .pi / 180)
        let chosen = try! concurrentMap(n) { i -> [Int] in
            let ranked = (0..<n).filter { $0 != i }.map { j -> (Int, Int) in
                var shared = 0
                for k in sample.indices
                {
                    if let a = rays[i][k], let b = rays[j][k], simd_dot(a, b) > smallest
                    {
                        shared += 1
                    }
                }
                return (j, shared)
            }.filter { $0.1 > sample.count / 50 }.sorted { $0.1 > $1.1 }.map(\.0)
            let near = ranked.prefix(neighbors / 2)
            let far = ranked.dropFirst(neighbors / 2)
            let spread = min(neighbors - neighbors / 2, far.count)
            let shared = near + (0..<spread).map { far[far.startIndex + $0 * far.count / spread] }
            let alike = (0..<n).filter { $0 != i && !shared.contains($0) }.map {
                ($0, simd_dot(cameras[i].rotation.2, cameras[$0].rotation.2))
            }
            .filter { $0.1 > smallest }.sorted { $0.1 > $1.1 }
            return shared + alike.prefix(neighbors - shared.count).map(\.0)
        }
        return pairs(chosen)
    }

    /// Partners per photo as a list of pairs without repeats.
    private static func pairs(_ chosen: [[Int]]) -> [(Int, Int)]
    {
        var pairs = Set<SIMD2<Int>>()
        for (i, list) in chosen.enumerated()
        {
            for j in list
            {
                pairs.insert(SIMD2(min(i, j), max(i, j)))
            }
        }
        return pairs.map { ($0.x, $0.y) }.sorted { $0 < $1 }
    }
}
