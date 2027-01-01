import Foundation
import simd

extension CameraRefinement
{
    /// Makes the given cameras exact, and finds out about their lenses.
    func solveStartingCameras() throws
    {
        applyTemplateFocals()
        if bends
        {
            try guessLenses()
        }
        try connect()
        log.append("\(features.map(\.count).reduce(0, +) / layout.shots.count) features per photo, \(pairs.count) pairs")
        // With all photos in it, this is most of the work. What follows makes it exact.
        let rough = isPosed && layout.shots.count > 30 ? 5 : 30
        try solve(Self.approximateRounds, iterations: rough, share: 0.6...0.62)
        if bends
        {
            try dropSmallDistortions()
            try reconnect()
            try solve([(12, 3), (5, 1.5)], iterations: rough, share: 0.62...0.64)
        }
        let given = startCameras.count { $0 != nil }
        looseCount = try release(limit: 5, keepsGroups: true)
        log.append("kept \(given - looseCount) of \(given) given cameras")
        if looseCount > 0
        {
            try connect()
            try solve([(5, 1.5)], share: 0.64...0.65)
        }
        lap("first solve")
    }

    /// Solves for all placed cameras, once per round. Without `usesAllPoints`, it goes by the points seen in the most photos. That takes a fraction of
    /// the time, and is close enough to start the last solve from.
    func solve(
        _ rounds: [Round], iterations: Int = 30, until: Double = 1e-4, shifts: Bool = false, usesAllPoints: Bool = false,
        share: ClosedRange<Double>
    ) throws
    {
        let length = (share.upperBound - share.lowerBound) / Double(rounds.count)
        for (index, round) in rounds.enumerated()
        {
            try solve(round, iterations: iterations, until: until, shifts: shifts, usesAllPoints: usesAllPoints) { done in
                try self.progress(share.lowerBound + length * (Double(index) + done))
            }
        }
    }

    private func solve(
        _ round: Round, iterations: Int, until: Double, shifts: Bool, usesAllPoints: Bool, progress: (Double) throws -> Void
    ) throws
    {
        let placed = cameras.indices.filter { cameras[$0] != nil }
        let useful = CameraRefiner.useful(try CameraRefiner.triangulate(tracks, cameras, limit: round.limit).compactMap { $0 })
        guard useful.count >= 50 else
        {
            throw GossamerError.scene(
                "Gossamer couldn't work out where these photos were taken. Take more of them, with a small step between one and the next, so that each shows most of what the one before does"
            )
        }
        // Few photos are solved quickly anyway, and need every point that holds them together.
        let usesAllPoints = usesAllPoints || placed.count < Self.manyPhotos
        let solved = usesAllPoints ? useful : CameraRefiner.leading(useful)
        let numbering = SolverNumbering(placed: placed, photoCount: cameras.count, groupOf: layout.groupOf) { fisheyes[$0] != nil }
        var solver = makeSolver(solved, numbering, shifts: shifts)
        try solver.solve(scale: round.scale, iterations: iterations, until: until, progress: progress)
        takeOver(solver, numbering)
        for lens in Set(placed.map { layout.lensOf[$0] })
        {
            distortions[lens] = solver.distortions[lens]
        }
        updateTemplates()
        try straighten()
        moveTracks()
        // Whoever watches sees all points, those left out of this solve where they were before it.
        let positions = usesAllPoints ? solver.points : useful.map(\.1)
        points = try concurrentElements(useful.count) { .init(position: positions[$0], color: Self.meanColor(useful[$0].0)) }
        watch?(cameras, points)
        logSolve(round, placed, solved.map(\.0))
    }

    private func makeSolver(_ solved: [(Track, SIMD3<Float>)], _ numbering: SolverNumbering, shifts: Bool) -> BundleAdjuster
    {
        BundleAdjuster(
            cameras: numbering.photos.map(solverCamera), lenses: numbering.photos.map { layout.lensOf[$0] }, distortions: distortions,
            bends: zip(canBend, layout.isFisheye).map { $0 || $1 }, shifts: shifts,
            isExact: zip(layout.isExact, layout.isFisheye).map { $0 && !$1 }, isFisheye: layout.isFisheye, rigs: numbering.rigs,
            turns: numbering.photos.map { fisheyes[layout.groupOf[$0]] == nil ? layout.shots[$0].turn : matrix_identity_float3x3 },
            points: solved.map(\.1), tracks: solverTracks(solved, numbering))
    }

    /// The solver sees fisheye photos whole.
    private func solverCamera(_ photo: Int) -> Camera
    {
        guard let lens = fisheyes[layout.groupOf[photo]] else
        {
            return cameras[photo]!
        }
        var whole = layout.wholeCamera(of: photo, cameras[photo]!)
        whole.focal = lens.focal
        whole.center = lens.center
        whole.width = lens.width
        whole.height = lens.height
        return whole
    }

    /// The solver works with distorted positions and its own numbers.
    private func solverTracks(_ solved: [(Track, SIMD3<Float>)], _ numbering: SolverNumbering) -> [Track]
    {
        let features = features
        // Nothing in here throws.
        return try! concurrentElements(solved.count) { index in
            var track = solved[index].0
            for k in track.observations.indices
            {
                let observation = track.observations[k]
                track.observations[k].position = features[observation.photo].positions[observation.feature]
                track.observations[k].photo = numbering.numbers[observation.photo]
            }
            return track
        }
    }

    private func takeOver(_ solver: BundleAdjuster, _ numbering: SolverNumbering)
    {
        for (photo, camera) in zip(numbering.photos, solver.cameras)
        {
            let group = layout.groupOf[photo]
            guard fisheyes[group] != nil else
            {
                cameras[photo] = camera
                continue
            }
            fisheyes[group]!.focal = camera.focal
            fisheyes[group]!.center = camera.center
            fisheyes[group]!.distortion = solver.distortions[layout.lensOf[photo]]
            for part in layout.members[group]
            {
                cameras[part] = layout.partCamera(of: part, camera)
            }
        }
    }

    private static func meanColor(_ track: Track) -> SIMD3<UInt8>
    {
        SIMD3<UInt8>(track.observations.reduce(SIMD3<Float>.zero) { $0 + SIMD3<Float>($1.color) } / Float(track.observations.count))
    }

    private func logSolve(_ round: Round, _ placed: [Int], _ solved: [Track])
    {
        let focal = cameras[placed[0]]!.focal
        let distortion = distortions[layout.lensOf[placed[0]]]
        log.append(
            String(
                format: "%d photos within %.0f px: %d points, %d observations, focal %.1f %.1f, distortion %.4f %.4f", placed.count,
                round.limit,
                solved.count, solved.reduce(0) { $0 + $1.observations.count }, focal.x, focal.y, distortion.k1, distortion.k2))
    }

    /// Takes back cameras that are not firmly tied to the largest set, whose position in it would be a guess. With
    /// `keepsGroups`, other sets that hold together by themselves stay too, for photos yet to be placed may tie them in.
    /// Returns how many it took back.
    func release(limit: Float, keepsGroups: Bool) throws -> Int
    {
        let seen = try CameraRefiner.triangulate(tracks, cameras, limit: limit).compactMap { solved in
            solved.map { Array(Set($0.0.observations.map { layout.groupOf[$0.photo] })) }
        }
        let groups = CameraRefiner.rigidGroups(layout.members.count, seen)
        let firm = (keepsGroups ? groups : Array(groups.prefix(1))).reduce(into: Set<Int>()) { $0.formUnion($1) }
        if keepsGroups, groups.count > 1
        {
            let others = groups.dropFirst().reduce(into: Set<Int>()) { $0.formUnion($1) }
            let shared = seen.count { !groups[0].isDisjoint(with: $0) && !others.isDisjoint(with: $0) }
            let sizes = groups.map { "\($0.count)" }.joined(separator: ", ")
            log.append("\(groups.count) sets hold together by themselves, of \(sizes) photos, tied by \(shared) points")
        }
        let loose = cameras.indices.filter { cameras[$0] != nil && !firm.contains(layout.groupOf[$0]) }
        guard !loose.isEmpty else
        {
            return 0
        }
        for photo in loose
        {
            cameras[photo] = nil
        }
        for pair in pairs.indices where !isPlaced(pairs[pair])
        {
            matches[pair] = nil
        }
        return loose.count
    }
}
