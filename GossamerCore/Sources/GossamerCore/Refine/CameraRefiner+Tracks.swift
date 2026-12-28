extension CameraRefiner
{
    /// Joins matches into tracks, most similar first, and never puts two features of one photo in a track.
    static func tracks(_ features: [Features], _ positions: [[SIMD2<Float>]], _ pairs: [(Int, Int)], _ matches: [[FeatureMatcher.Match]])
        -> [Track]
    {
        // Features are numbered through all photos.
        var offsets = [0]
        var photoOf: [Int32] = []
        for (photo, own) in features.enumerated()
        {
            offsets.append(offsets.last! + own.count)
            photoOf.append(contentsOf: repeatElement(Int32(photo), count: own.count))
        }
        var joiner = TrackJoiner(photoOf: photoOf)
        for link in links(pairs, matches, offsets)
        {
            joiner.join(link.first, link.second)
        }
        return joiner.chains.map { chain in
            Track(
                observations: chain.map {
                    let photo = Int(photoOf[$0])
                    let feature = $0 - offsets[photo]
                    return .init(
                        photo: photo, position: positions[photo][feature], color: features[photo].colors[feature], feature: feature)
                })
        }
    }

    /// All matches with features numbered through all photos, most similar first.
    private static func links(_ pairs: [(Int, Int)], _ matches: [[FeatureMatcher.Match]], _ offsets: [Int])
        -> [(angle: Float, first: Int32, second: Int32)]
    {
        var links: [(angle: Float, first: Int32, second: Int32)] = []
        links.reserveCapacity(matches.reduce(0) { $0 + $1.count })
        for (pair, list) in zip(pairs, matches)
        {
            for match in list
            {
                links.append((match.angle, Int32(offsets[pair.0] + match.a), Int32(offsets[pair.1] + match.b)))
            }
        }
        links.sort { $0.angle < $1.angle }
        return links
    }
}
