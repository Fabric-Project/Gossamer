import Foundation
import simd

extension CameraRefinement
{
    /// Moves parts that share next to nothing with the largest one to where the phone says they are, seen from it. Nothing else holds them there.
    func arrangeGroups() throws
    {
        let solved = try CameraRefiner.triangulate(tracks, cameras, limit: 2).compactMap {
            $0.map { Set($0.0.observations.map { layout.groupOf[$0.photo] }) }
        }
        let groups = CameraRefiner.rigidGroups(layout.members.count, solved.map(Array.init))
        guard groups.count > 1, let main = similarityFromPhone(groups[0], cameras) else
        {
            return
        }
        let before = cameras
        for group in groups.dropFirst()
        {
            let shared = solved.count { !$0.isDisjoint(with: groups[0]) && !$0.isDisjoint(with: group) }
            guard shared < 10, let own = similarityFromPhone(group, before) else
            {
                continue
            }
            let turn = own.rotation.inverse
            let back = Similarity(scale: 1 / own.scale, rotation: turn, translation: -turn.act(own.translation) / own.scale)
            for i in cameras.indices where group.contains(layout.groupOf[i])
            {
                cameras[i] = before[i].map { main.applied(to: back.applied(to: $0)) }
            }
            log.append("put \(group.count) photos where the phone says")
        }
    }

    /// From where the phone says that these groups are to where they are now
    private func similarityFromPhone(_ groups: Set<Int>, _ now: [Camera?]) -> Similarity?
    {
        let own = cameras.indices.filter { groups.contains(layout.groupOf[$0]) }
        return Similarity(moving: own.compactMap { i in startCameras[i].flatMap { start in now[i].map { (start, $0) } } })
    }
}
