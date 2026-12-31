/// Joins features that show the same thing into chains, which never have two features of one photo.
///
/// A chain starts at its root. Chains are joined in place, for there are millions of links.
struct TrackJoiner
{
    /// Per feature, its photo. Features are numbered through all photos.
    private let photoOf: [Int32]
    private var parent: [Int32]
    /// Per root, the last feature of its chain, and how long that is
    private var last: [Int32]
    private var length: [Int32]
    /// Per root, one bit for each photo of its chain, which photos 64 apart share. Mostly tells that two chains have no photo in common without
    /// walking along them.
    private var photos: [UInt64]
    /// Per feature, the next one of its chain, or -1
    private var next: [Int32]

    init(photoOf: [Int32])
    {
        self.photoOf = photoOf
        parent = Array(0..<Int32(photoOf.count))
        last = parent
        length = [Int32](repeating: 1, count: photoOf.count)
        photos = photoOf.map { 1 << UInt64($0 % 64) }
        next = [Int32](repeating: -1, count: photoOf.count)
    }

    /// Joins the chains of two features, unless both have a feature of the same photo.
    mutating func join(_ first: Int32, _ second: Int32)
    {
        var longer = root(first)
        var shorter = root(second)
        guard longer != shorter, !sharePhoto(longer, shorter) else
        {
            return
        }
        if length[Int(longer)] < length[Int(shorter)]
        {
            swap(&longer, &shorter)
        }
        parent[Int(shorter)] = longer
        next[Int(last[Int(longer)])] = shorter
        last[Int(longer)] = last[Int(shorter)]
        length[Int(longer)] += length[Int(shorter)]
        photos[Int(longer)] |= photos[Int(shorter)]
    }

    private mutating func root(_ feature: Int32) -> Int32
    {
        var feature = feature
        while parent[Int(feature)] != feature
        {
            parent[Int(feature)] = parent[Int(parent[Int(feature)])]
            feature = parent[Int(feature)]
        }
        return feature
    }

    /// For two roots
    private func sharePhoto(_ first: Int32, _ second: Int32) -> Bool
    {
        guard photos[Int(first)] & photos[Int(second)] != 0 else
        {
            return false
        }
        var feature = first
        while feature >= 0
        {
            if hasPhoto(photoOf[Int(feature)], second)
            {
                return true
            }
            feature = next[Int(feature)]
        }
        return false
    }

    private func hasPhoto(_ photo: Int32, _ chain: Int32) -> Bool
    {
        var feature = chain
        while feature >= 0
        {
            if photoOf[Int(feature)] == photo
            {
                return true
            }
            feature = next[Int(feature)]
        }
        return false
    }

    /// The features of each chain of two or more, by the number of its root.
    var chains: [[Int]]
    {
        parent.indices.filter { parent[$0] == $0 && next[$0] >= 0 }.map(chain)
    }

    private func chain(_ root: Int) -> [Int]
    {
        var features: [Int] = []
        features.reserveCapacity(Int(length[root]))
        var feature = Int32(root)
        while feature >= 0
        {
            features.append(Int(feature))
            feature = next[Int(feature)]
        }
        return features
    }
}
