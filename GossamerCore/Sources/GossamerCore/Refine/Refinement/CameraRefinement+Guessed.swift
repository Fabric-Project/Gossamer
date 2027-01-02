import Foundation
import simd

extension CameraRefinement
{
    /// How far the starting cameras may be turned wrong within a set of photos, in degrees at the median, to go by them between two sets
    private static let trustedTurn: Float = 2

    /// Sets of photos that hold together by themselves, but share too little with the rest to be placed exactly, go where the starting cameras saw
    /// them. That is about 1° off. Without them, whole sides of a scene would be missing.
    ///
    /// Only where matches link a set to the rest, and where the starting cameras were right within both. `before` has the sets as they were last solved.
    func placeGroupsByStart(_ before: Snapshot) throws
    {
        let lost = Set(layout.members.indices.filter { cameras[layout.members[$0][0]] == nil })
        let groups = try rigidGroups(before.tracks, before.cameras).filter { $0.isSubset(of: lost) }
        guard let main = startToNow(Set(layout.members.indices).subtracting(lost), cameras) else
        {
            return
        }
        var open = groups.compactMap { group in startToNow(group, before.cameras).map { (group: group, fromStart: $0) } }
        while let next = open.firstIndex(where: { isLinked($0.group, before.matches) })
        {
            let (group, fromStart) = open.remove(at: next)
            let move = main.after(fromStart.inverse)
            for photo in cameras.indices where group.contains(layout.groupOf[photo])
            {
                cameras[photo] = before.cameras[photo].map { move.applied(to: $0) }
            }
            log.append("put \(group.count) photos where the starting cameras saw them")
            try connect()
        }
    }

    private func rigidGroups(_ tracks: [Track], _ cameras: [Camera?]) throws -> [Set<Int>]
    {
        let seen = try CameraRefiner.triangulate(tracks, cameras, limit: 2).compactMap { solved in
            solved.map { Array(Set($0.0.observations.map { layout.groupOf[$0.photo] })) }
        }
        return CameraRefiner.rigidGroups(layout.members.count, seen)
    }

    /// From the starting cameras of these groups to where they are in `now`, or nil if they don't agree
    private func startToNow(_ groups: Set<Int>, _ now: [Camera?]) -> Similarity?
    {
        let both = cameras.indices.filter { groups.contains(layout.groupOf[$0]) }.compactMap { photo in
            startCameras[photo].flatMap { start in now[photo].map { (start, $0) } }
        }
        guard both.count >= 3, let found = Similarity(moving: both) else
        {
            return nil
        }
        let turns = both.map { start, now -> Float in
            let turn = simd_quatd(found.applied(to: start).matrix * now.matrix.transpose)
            return Float(2 * atan2(simd_length(turn.imag), abs(turn.real)) * 180 / .pi)
        }
        return PoseComparison.median(turns) < Self.trustedTurn ? found : nil
    }

    /// Whether matches that agree with cameras tie one of these groups to a placed photo
    private func isLinked(_ groups: Set<Int>, _ matches: [[FeatureMatcher.Match]?]) -> Bool
    {
        pairs.indices.contains { pair in
            guard let found = matches[pair], !found.isEmpty else
            {
                return false
            }
            let (a, b) = pairs[pair]
            let isIn = (groups.contains(layout.groupOf[a]), groups.contains(layout.groupOf[b]))
            return isIn.0 && cameras[b] != nil || isIn.1 && cameras[a] != nil
        }
    }
}
