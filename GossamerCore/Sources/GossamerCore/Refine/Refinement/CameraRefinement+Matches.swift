import simd

extension CameraRefinement
{
    /// `load` passes on the photos at the size of their cameras, a few at a time. It is not needed if `found` already has their features.
    func findFeatures(
        gpu: GPU, limit: Int, found: BackgroundJob<[Features]>? = nil,
        load: (([(photo: Int, image: PixelImage)]) throws -> Void) throws -> Void
    ) throws
    {
        if let found = try found?.valueUnlessFailed()
        {
            features = found
        }
        else
        {
            let finder = try FeatureFinder(gpu: gpu)
            try load { batch in
                try progress(0.2 * Double(features.count) / Double(layout.shots.count))
                features += try finder.find(batch.map(\.image), limit: limit)
            }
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

    /// With `overlaps`, pairs that the first solve has no use for go to `lateMatches`.
    func findCandidates(gpu: GPU, overlaps: Bool) throws
    {
        let matcher = try FeatureMatcher(gpu: gpu, features: features)
        let late = overlaps ? pairs.indices.filter { !isPlaced(pairs[$0]) } : []
        candidates = [[FeatureMatcher.Match]](repeating: [], count: pairs.count)
        let early = late.isEmpty ? Array(pairs.indices) : pairs.indices.filter { isPlaced(pairs[$0]) }
        setCandidates(of: early, try compare(early.map { pairs[$0] }, with: matcher) { try progress(0.2 + 0.4 * $0) })
        lap("matching")
        guard !late.isEmpty else
        {
            gpu.forget()
            return
        }
        let latePairs = late.map { pairs[$0] }
        let isTake = keepsGroups
        let job = BackgroundJob { try isTake ? matcher.match(latePairs) : matcher.matchSparingly(latePairs) }
        lateMatches = LateMatches(pairs: late, matcher: matcher, job: job)
    }

    private func compare(
        _ some: [(Int, Int)], with matcher: FeatureMatcher, progress: (Double) throws -> Void = { _ in }
    ) throws -> [[FeatureMatcher.Match]]
    {
        // Only takes of several movies keep groups.
        try keepsGroups ? matcher.match(some, progress: progress) : matcher.matchSparingly(some, progress: progress)
    }

    /// Waits for the matches that were left for later.
    func addLateMatches(gpu: GPU) throws
    {
        guard let late = lateMatches else
        {
            return
        }
        setCandidates(of: late.pairs, try late.job.valueUnlessFailed() ?? compare(late.pairs.map { pairs[$0] }, with: late.matcher))
        lateMatches = nil
        gpu.forget()
        lap("matching")
    }

    private func setCandidates(of some: [Int], _ found: [[FeatureMatcher.Match]])
    {
        for (pair, matches) in zip(some, found)
        {
            candidates[pair] = matches
        }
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
        let positions = idealPositions
        moved.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let moved = buffer
            concurrentChunks(moved.count, size: 2048) { range in
                for track in range
                {
                    for index in moved[track].observations.indices
                    {
                        let observation = moved[track].observations[index]
                        moved[track].observations[index].position = positions[observation.photo][observation.feature]
                    }
                }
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
