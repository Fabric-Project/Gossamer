extension FeatureMatcher
{
    /// A photo is well held by this many others that each share this many matches with it. Photos are also placed from 200 points at first.
    private static let enoughPartners = 5, enoughMatches = 200

    /// Compares half of the features first, which takes a quarter of the time. All of them are only compared for photos that too few others
    /// hold in place. Counts what earlier calls have found, too.
    ///
    /// Not for several movies of one moment: frames of a camera that stands still match each other well, but don't tell where it stands.
    func matchSparingly(_ photoPairs: [(Int, Int)], progress: (Double) throws -> Void = { _ in }) throws -> [[Match]]
    {
        let half = (counts.max() ?? 0) / 2
        var matches = try match(photoPairs, limit: half) { try progress($0 / 2) }
        notePartners(photoPairs, matches)
        let weak = photoPairs.indices.filter { needsAll(photoPairs[$0], after: half) }
        let found = try match(weak.map { photoPairs[$0] }) { try progress(0.5 + $0 / 2) }
        for (pair, all) in zip(weak, found)
        {
            matches[pair] = all
        }
        return matches
    }

    private func notePartners(_ photoPairs: [(Int, Int)], _ matches: [[Match]])
    {
        for (pair, found) in zip(photoPairs, matches) where found.count >= Self.enoughMatches
        {
            partners[pair.0].insert(pair.1)
            partners[pair.1].insert(pair.0)
        }
    }

    private func needsAll(_ pair: (Int, Int), after limit: Int) -> Bool
    {
        let isHeld = [pair.0, pair.1].allSatisfy { partners[$0].count >= Self.enoughPartners }
        return !isHeld && max(counts[pair.0], counts[pair.1]) > limit
    }
}
