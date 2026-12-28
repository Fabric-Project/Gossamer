extension Densifier
{
    /// What replaces the splats: those that stay, and new ones made from others.
    struct Generation
    {
        var survivors: [Int32] = []
        var children: [TrainingState.Child] = []

        var count: Int { survivors.count + children.count }

        /// Undoes the splits and clones that are needed least, so that no more than `most` splats are left, if that is enough.
        mutating func limit(to most: Int, need: (Int) -> Float)
        {
            let stays = Set(survivors)
            var pieces: [Int32: Int] = [:]
            for child in children
            {
                pieces[child.parent, default: 0] += 1
            }
            let replaced = pieces.keys.count { !stays.contains($0) }
            var room = most - survivors.count - replaced
            var undone = Set<Int32>()
            let needs = pieces.keys.sorted().map { (parent: $0, need: need(Int($0))) }
            for (parent, _) in needs.sorted(by: { $0.need > $1.need })
            {
                let count = pieces[parent]!
                let added = stays.contains(parent) ? count : count - 1
                if added <= max(room, 0)
                {
                    room -= added
                }
                else
                {
                    undone.insert(parent)
                }
            }
            children.removeAll { undone.contains($0.parent) }
            survivors = (survivors + undone.subtracting(stays)).sorted()
        }
    }
}
