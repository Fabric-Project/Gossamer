import Foundation
import simd

extension CameraRefinement
{
    func makeResult() throws -> CameraRefiner.Result
    {
        logTurnsFromPhone()
        let solved = try CameraRefiner.triangulate(tracks, cameras, limit: 2).compactMap { $0 }
        let placed = cameras.indices.filter { cameras[$0] != nil }
        let gains = photoGains(solved.map(\.0))
        var points = try concurrentElements(solved.count) { index in
            ColmapScene.Point(position: solved[index].1, color: Self.color(solved[index].0, gains))
        }
        // Distances have no unit. Putting the median point 5 units away suits the trainer's near plane.
        let distance = PoseComparison.median(solved.flatMap(distances))
        let unit = Similarity(scale: 5 / distance, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
        for index in points.indices
        {
            points[index].position = unit.applied(to: points[index].position)
        }
        let support = photoSupport(solved.map(\.0))
        lap("last solve")
        return CameraRefiner.Result(
            photos: placed, distortions: placed.map(distortion), fisheyes: placed.map { fisheyes[layout.groupOf[$0]] },
            gains: placed.map { gains[$0] }, support: placed.map { support[$0] },
            views: placed.map { .init(url: layout.shots[$0].url, camera: unit.applied(to: cameras[$0]!)) }, points: points,
            medianError: PoseComparison.median(solved.flatMap(errors)),
            leftOut: CameraRefiner.explain(
                cameras.indices.filter { cameras[$0] == nil }, details: features.map(\.count), pairs: pairs,
                matches: candidates.map(\.count)))
    }

    private func logTurnsFromPhone()
    {
        let guide = TurnGuide(layout.shots.map(\.sensed), cameras)
        let off = cameras.indices.compactMap { i in cameras[i].flatMap { guide.error(of: i, $0) } }.sorted()
        guard let most = off.last else
        {
            return
        }
        log.append(
            String(
                format: "turned otherwise than the phone says: %.2f median, %.2f at 90%%, %.1f max degrees, of %d photos",
                off[off.count / 2], off[off.count * 9 / 10], most, off.count))
    }

    private func distortion(_ photo: Int) -> Distortion
    {
        let lens = layout.lensOf[photo]
        return layout.isFisheye[lens] ? Distortion() : distortions[lens]
    }

    /// Per photo, what to multiply its light by so that all agree on colors. The same for all of a group.
    private func photoGains(_ tracks: [Track]) -> [SIMD3<Float>]
    {
        let ofGroups = ColorMatch.gains(
            layout.members.count,
            tracks.map { track in
                Track(
                    observations: track.observations.map {
                        var observation = $0
                        observation.photo = layout.groupOf[$0.photo]
                        return observation
                    })
            })
        return layout.groupOf.map { ofGroups[$0] }
    }

    private static func color(_ track: Track, _ gains: [SIMD3<Float>]) -> SIMD3<UInt8>
    {
        var color = SIMD3<Float>.zero
        for observation in track.observations
        {
            color += ColorMatch.apply(gains[observation.photo], to: SIMD3<Float>(observation.color))
        }
        return SIMD3<UInt8>(color / Float(track.observations.count))
    }

    /// Per observation, how far its point is from where the photo shows it, in pixels
    private func errors(_ track: Track, _ position: SIMD3<Float>) -> [Float]
    {
        track.observations.map { CameraRefiner.error(cameras[$0.photo]!, position, $0.position) }
    }

    /// Per observation, how far its point is from the camera
    private func distances(_ track: Track, _ position: SIMD3<Float>) -> [Float]
    {
        track.observations.map {
            let camera = cameras[$0.photo]!
            return simd_dot(camera.rotation.2, position) + camera.translation.z
        }
    }

    /// Per photo, how many points hold it in place. Parts of one photo hold each other.
    private func photoSupport(_ tracks: [Track]) -> [Int]
    {
        var support = [Int](repeating: 0, count: layout.members.count)
        for track in tracks
        {
            for observation in track.observations
            {
                support[layout.groupOf[observation.photo]] += 1
            }
        }
        return layout.groupOf.map { support[$0] }
    }
}
