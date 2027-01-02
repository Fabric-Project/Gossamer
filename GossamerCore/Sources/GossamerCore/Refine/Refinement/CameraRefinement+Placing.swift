import Foundation
import simd

extension CameraRefinement
{
    /// Places all photos, and those that end up apart from the rest again up to `retries` times.
    ///
    /// Two sets of photos may each be right by themselves, but not where one is in the other. Then nothing between them
    /// fits. Once only the larger one is left, the rest can find their places in it.
    func placeAll(retries: Int) throws
    {
        var dropped = try placePhotos()
        for _ in 0..<retries where dropped > 0
        {
            let before = snapshot()
            let count = placedCount
            dropped = try placePhotos(beyond: count)
            log.append("placed again: \(count) photos before, \(placedCount) now")
            if placedCount <= count
            {
                restore(before)
                break
            }
        }
        // Posed photos and takes of several movies keep all sets anyway.
        if let lastSolved, !isPosed, !keepsGroups
        {
            try placeGroupsByStart(lastSolved)
        }
    }

    /// Places the photos without a camera, then solves for all, and takes back those that are not tied to the rest. Returns
    /// how many those are. Does nothing if there are no more than `known` cameras after placing.
    private func placePhotos(beyond known: Int? = nil) throws -> Int
    {
        let changed = looseCount + (try placeUnplaced()) + (try correctPlaced())
        lap("placing")
        if let known, placedCount <= known
        {
            return 0
        }
        try progress(0.8)
        // Where the phone's poses held, all were solved together already.
        if !isPosed || changed * 10 > layout.shots.count
        {
            try solveAnew()
        }
        // Each round starts where the last one ended, so only the last needs to settle.
        try solve(Array(Self.exactRounds.dropLast()), until: 1e-3, shifts: true, share: 0.88...0.95)
        try solve(Array(Self.exactRounds.suffix(1)), until: 1e-5, shifts: true, usesAllPoints: true, share: 0.95...1)
        logTurns()
        lastSolved = snapshot()
        // The phone knows where parts are that see too little of each other.
        let dropped = try release(limit: 2, keepsGroups: isPosed || keepsGroups)
        if dropped > 0
        {
            log.append("released \(dropped) photos")
            try connect()
        }
        if isPosed
        {
            try arrangeGroups()
        }
        lap("last solve")
        return dropped
    }

    /// Where two stretches of photos disagree, points keep only the larger half of their observations, and what could pull
    /// the stretches together is lost. So this starts over with all matches and a wide limit.
    private func solveAnew() throws
    {
        try reconnect()
        try solve([(40, 8), (12, 3)], iterations: 15, until: 1e-3, shifts: true, share: 0.8...0.88)
    }

    /// Things can look alike from opposite sides, and a few dozen matches may agree on the wrong one. True neighbors share
    /// many more, so photos with the most go first, and starting cameras veto what contradicts them. Returns how
    /// many photos were placed.
    private func placeUnplaced() throws -> Int
    {
        var placed = 0
        var unsolved = 0
        while cameras.contains(where: { $0 == nil })
        {
            let open = layout.members.indices.filter { cameras[layout.members[$0][0]] == nil }
            let done = 0.65 + 0.15 * (1 - Double(open.count) / Double(layout.members.count))
            try progress(done)
            guard let (count, isNewLens) = placeSurest(open, try locate(open)) else
            {
                break
            }
            unsolved += count
            placed += count
            if isNewLens
            { // Its photos must agree on one focal length first
                updateTemplates()
                applyTemplateFocals()
            }
            watch?(cameras, points)
            try connect()
            // Solving again is only worth its time once enough has changed.
            if unsolved * 5 > layout.members.count || isNewLens, cameras.contains(where: { $0 == nil })
            {
                try solve([(8, 2)], iterations: 10, share: done...done)
                unsolved = 0
            }
        }
        return placed
    }

    /// Places the groups that most details agree on. Returns how many, and whether one of them has a lens that no placed photo had, or nil
    /// if there are none.
    private func placeSurest(_ groups: [Int], _ located: [LocatedGroup?]) -> (count: Int, isNewLens: Bool)?
    {
        guard let fewest = [200, 100, 50, 25].first(where: { least in located.contains { ($0?.details ?? 0) >= least } }) else
        {
            return nil
        }
        var count = 0
        var isNewLens = false
        for (group, result) in zip(groups, located)
        {
            if let result, result.details >= fewest
            {
                place(group, result.camera)
                count += 1
                isNewLens = isNewLens || !isKnown[layout.lensOf[layout.members[group][0]]]
            }
        }
        log.append("placed \(count) of \(groups.count) photos, with at least \(fewest) points each")
        return (count, isNewLens)
    }

    /// The first photos had little to go by, and may have settled in the wrong place. Now their true neighbors are known. Returns
    /// how many were moved.
    private func correctPlaced() throws -> Int
    {
        let placed = layout.members.indices.filter { cameras[layout.members[$0][0]] != nil }
        var corrected = Set<Int>()
        for (group, result) in zip(placed, try locate(placed))
        {
            if let result, result.moved, result.details >= 50
            {
                place(group, result.camera)
                corrected.formUnion(layout.members[group])
            }
        }
        guard !corrected.isEmpty else
        {
            return 0
        }
        log.append("moved \(corrected.count) photos to where their neighbors put them")
        for pair in pairs.indices where corrected.contains(pairs[pair].0) || corrected.contains(pairs[pair].1)
        {
            matches[pair] = nil
        }
        try connect()
        return corrected.count
    }

    private func place(_ group: Int, _ camera: Camera)
    {
        let photos = layout.members[group]
        for photo in photos
        {
            cameras[photo] = layout.camera(of: photo, from: photos[0], camera)
        }
    }

    /// Where the points of `tracks` put each of these groups
    private func locate(_ groups: [Int]) throws -> [LocatedGroup?]
    {
        let locator = GroupLocator(
            layout: layout, pairs: pairs, candidates: candidates, startCameras: startCameras, cameras: cameras, templates: templates,
            isKnown: isKnown, positions: idealPositions, points: try pointsOfFeatures(),
            guide: TurnGuide(layout.shots.map(\.sensed), cameras))
        return try concurrentMap(groups.count) { locator.locate(groups[$0]) }
    }

    /// Per photo and feature, its point if there is one
    private func pointsOfFeatures() throws -> [[SIMD3<Float>?]]
    {
        var points = features.map { [SIMD3<Float>?](repeating: nil, count: $0.count) }
        for case let (track, position)? in try CameraRefiner.triangulate(tracks, cameras, limit: 4)
        {
            for observation in track.observations
            {
                points[observation.photo][observation.feature] = position
            }
        }
        return points
    }

    private func logTurns()
    {
        let turns = cameras.indices.filter { startCameras[$0] != nil && cameras[$0] != nil }.map {
            CameraRefiner.turnedAway($0, cameras[$0]!, startCameras, cameras)
        }
        if let worst = turns.max()
        {
            log.append(
                String(format: "turned from the starting cameras by %.1f median, %.1f max degrees", PoseComparison.median(turns), worst))
        }
    }
}
