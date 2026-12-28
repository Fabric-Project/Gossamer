import simd

extension CameraRefinement
{
    /// `load` passes on the photos at the size of their cameras, a few at a time.
    func findFeatures(gpu: GPU, limit: Int, load: (([(photo: Int, image: PixelImage)]) throws -> Void) throws -> Void) throws
    {
        let finder = try FeatureFinder(gpu: gpu)
        try load { batch in
            try progress(0.2 * Double(features.count) / Double(layout.shots.count))
            features += try finder.find(batch.map(\.image), limit: limit)
        }
        precondition(features.count == layout.shots.count)
        // From here on, details of fisheye photos are where they are in the whole photo.
        for photo in features.indices
        {
            features[photo] = layout.wholePhotoFeatures(features[photo], photo)
        }
        idealPositions = features.map(\.positions)
        gpu.forget()
        lap("features")
    }

    func findCandidates(gpu: GPU) throws
    {
        candidates = try FeatureMatcher(gpu: gpu, features: features).match(pairs) { try progress(0.2 + 0.4 * $0) }
        gpu.forget()
        lap("matching")
    }

    /// Updates `idealPositions` after lenses changed.
    func straighten() throws
    {
        let layout = layout
        let features = features
        let distortions = distortions
        let templates = templates
        let fisheyes = fisheyes
        idealPositions = try concurrentMap(features.count) { photo in
            let positions = features[photo].positions
            if let lens = fisheyes[layout.groupOf[photo]]
            {
                return positions.map { layout.flatPosition($0, photo, lens) }
            }
            let distortion = distortions[layout.lensOf[photo]]
            return distortion == Distortion() ? positions : positions.map { distortion.straightened($0, templates[photo]) }
        }
    }

    /// Moves the observations of `tracks` to where `idealPositions` are now.
    func moveTracks()
    {
        var moved = tracks
        tracks = []
        for track in moved.indices
        {
            for index in moved[track].observations.indices
            {
                let observation = moved[track].observations[index]
                moved[track].observations[index].position = idealPositions[observation.photo][observation.feature]
            }
        }
        tracks = moved
    }

    /// Checks the pairs that have cameras by now, and joins their matches to tracks.
    func connect() throws
    {
        let unchecked = pairs.indices.filter { matches[$0] == nil && isPlaced(pairs[$0]) }
        for (pair, kept) in zip(unchecked, try agreeingCandidates(unchecked))
        {
            matches[pair] = kept
        }
        let used = pairs.indices.filter { !(matches[$0] ?? []).isEmpty }
        tracks = CameraRefiner.tracks(features, idealPositions, used.map { pairs[$0] }, used.map { matches[$0]! })
    }

    /// For each of these pairs, the candidates that fit its two cameras
    private func agreeingCandidates(_ wanted: [Int]) throws -> [[FeatureMatcher.Match]]
    {
        let cameras = cameras
        let positions = idealPositions
        let pairs = pairs
        let candidates = candidates
        return try concurrentMap(wanted.count) { index in
            let pair = wanted[index]
            let (first, second) = pairs[pair]
            return PairGeometry.inliers(
                candidates[pair].map { positions[first][$0.a] }, candidates[pair].map { positions[second][$0.b] },
                from: cameras[first]!, to: cameras[second]!
            ).map { candidates[pair][$0] }
        }
    }

    /// Checks all pairs anew, for more matches hold now.
    func reconnect() throws
    {
        for pair in matches.indices
        {
            matches[pair] = nil
        }
        try connect()
    }
}
