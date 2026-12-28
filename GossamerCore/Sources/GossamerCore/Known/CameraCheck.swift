import Foundation
import simd

/// Finds out whether cameras from a file fit the photos, for a wrong name, a camera that was bumped or a cropped photo would only show as a
/// blurry splat. Details that two photos share must lie on the line that both cameras allow.
///
/// This can't notice a camera that only moved along those lines. With few points in the file, it also finds some.
struct CameraCheck
{
    /// Photos at most, of more only some are looked at
    private static let mostPhotos = 40
    private static let centers = 12, partners = 2, neighbors = 4
    /// Pixels that a detail may be off its line
    private static let distance = 4.0
    /// Matches of a pair needed to tell anything, and the share of them that must be on their lines
    private static let enoughMatches = 30, leastShare = 0.2
    private static let enoughPoints = 100
    static let size = 1600

    let gpu: GPU

    /// `load` passes on the photos asked for, at most `size` large.
    func run(_ found: Reconstruction, slanted: Bool = false, load: ([Int]) throws -> [PixelImage]) throws -> Reconstruction
    {
        let needsPoints = found.points.count < Self.enoughPoints
        let cameras = found.shots.map(\.straightCamera)
        let (judged, pairs) = choose(cameras, found.points.map(\.position), all: needsPoints)
        let used = Array(Set(pairs.flatMap { [$0.0, $0.1] })).sorted()
        let place = Dictionary(uniqueKeysWithValues: used.enumerated().map { ($1, $0) })
        let local = pairs.map { (place[$0.0]!, place[$0.1]!) }
        let seen = try look(at: used.map { found.shots[$0] }, slanted, load)
        let matches = try FeatureMatcher(gpu: gpu, features: seen.map(\.features)).match(local)
        try Interruption.check()
        let agreeing = zip(local, matches).map { pair, matches in Self.agreeing(matches, seen[pair.0], seen[pair.1]) }
        var result = found
        result.needsCheck = false
        for shot in judged
        {
            let own = pairs.indices.filter { (pairs[$0].0 == shot || pairs[$0].1 == shot) && matches[$0].count >= Self.enoughMatches }
            let best = own.map { Double(agreeing[$0].count) / Double(matches[$0].count) }.max()
            result.shots[shot].fits = best.map { $0 >= Self.leastShare }
        }
        let told = judged.compactMap { result.shots[$0].fits }
        guard told.count < 3 || told.count(where: { $0 }) * 2 > told.count else
        {
            throw GossamerError.scene(
                "The cameras from the file don't fit what the photos show. Their names or their order may be mixed up. Let Gossamer find the cameras instead")
        }
        if needsPoints
        {
            try addPoints(to: &result, used, seen, local, agreeing)
        }
        return result
    }

    /// A few photos and their nearest partners, or all if there are few
    private func choose(_ cameras: [Camera], _ points: [SIMD3<Float>], all: Bool) -> (judged: [Int], pairs: [(Int, Int)])
    {
        let count = cameras.count
        if count <= 8
        {
            return (Array(0..<count), (0..<count).flatMap { a in (a + 1..<max(count, a + 1)).map { (a, $0) } })
        }
        let pairs = CameraRefiner.overlapping(cameras, points, neighbors: Self.neighbors * (all ? 2 : 1))
        guard count > Self.mostPhotos, !all else
        {
            return (Array(0..<count), pairs)
        }
        let judged = (0..<Self.centers).map { $0 * count / Self.centers }
        let chosen = judged.flatMap { center in pairs.filter { $0.0 == center || $0.1 == center }.prefix(Self.partners) }
        return (judged, chosen)
    }

    private func look(at shots: [Reconstruction.Shot], _ slanted: Bool, _ load: ([Int]) throws -> [PixelImage]) throws -> [Seen]
    {
        let finder = try FeatureFinder(gpu: gpu)
        return try stride(from: 0, to: shots.count, by: 8).flatMap { start in
            try Interruption.check()
            let some = Array(shots[start..<min(start + 8, shots.count)])
            let images = try load(some.map(\.photo))
            // An empty room has little noise, and movies are few and far apart.
            let features =
                slanted ? try finder.find(images, limit: 16384, contrast: 0.0015, slanted: true) : try finder.find(images, limit: 4096)
            return zip(some, zip(images, features)).map { Seen($0, size: ($1.0.width, $1.0.height), $1.1) }
        }
    }

    /// The matches that both cameras allow
    private static func agreeing(_ matches: [FeatureMatcher.Match], _ a: Seen, _ b: Seen) -> [FeatureMatcher.Match]
    {
        guard let motion = PairMotion(from: a.camera, to: b.camera) else
        {
            return []
        }
        let lines = PairMatches(matches.map { a.positions[$0.a] }, matches.map { b.positions[$0.b] }, from: a.camera, to: b.camera)
        let essential = motion.essential
        return matches.indices.filter { abs(lines.error(essential, 1, $0)) < distance }.map { matches[$0] }
    }

    /// Rigs are often measured without points, but training starts from them, and they tell how far away everything is.
    private func addPoints(
        to found: inout Reconstruction, _ used: [Int], _ seen: [Seen], _ pairs: [(Int, Int)], _ matches: [[FeatureMatcher.Match]]
    ) throws
    {
        let cameras = seen.map(\.camera)
        let tracks = CameraRefiner.tracks(seen.map(\.features), seen.map(\.positions), pairs, matches)
        let points = try CameraRefiner.triangulate(tracks, cameras, limit: 3).compactMap { $0 }
        guard points.count >= Self.enoughPoints else
        {
            throw GossamerError.scene(
                "The file has no points, and the photos share too little to find some. Let Gossamer find the cameras instead")
        }
        let depths = points.flatMap { track, position in
            track.observations.map { simd_dot(cameras[$0.photo].rotation.2, position) + cameras[$0.photo].translation.z }
        }
        let factor = Float(KnownCameras.usualDepth) / PoseComparison.median(depths)
        found.points = points.map { track, position in
            let color = track.observations.reduce(SIMD3<Float>.zero) { $0 + SIMD3<Float>($1.color) } / Float(track.observations.count)
            return ColmapScene.Point(position: position * factor, color: SIMD3<UInt8>(color))
        }
        for index in found.shots.indices
        {
            found.shots[index].camera.translation *= factor
        }
        found.origin = (found.origin ?? Placement()).scaled(by: Double(factor))
        let errors = points.flatMap { track, position in
            track.observations.map { CameraRefiner.error(cameras[$0.photo], position, $0.position) }
        }
        found.medianError = PoseComparison.median(errors)
        for (track, _) in points
        {
            for seen in track.observations
            {
                found.shots[used[seen.photo]].support += 1
            }
        }
    }
}
