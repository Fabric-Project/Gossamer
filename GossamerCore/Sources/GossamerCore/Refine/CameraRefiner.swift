import Foundation
import Metal
import simd

/// How many details are compared per photo at most. More can hold photos in place that overlap little. The time to compare
/// them grows with the square.
public enum MatchCount: String, CaseIterable, Sendable {
    case fast, balanced, high

    var details: Int { switch self { case .fast: 8192; case .balanced: 12288; case .high: 16384 } }
}

/// Turns approximate cameras into exact ones: finds the same details in many photos, then solves for the cameras and
/// points that explain where they appear. Photos without a camera are placed along the way.
public final class CameraRefiner {
    /// A photo to find the camera of.
    struct Shot: Sendable {
        var url: URL
        /// An approximate camera, if there is one.
        var start: Camera?
        /// Size, and a guess of the focal length for photos whose lens has no approximate camera.
        var guess: Camera
        /// Photos with equal numbers share a lens.
        var lens = 0
        /// Photos with equal numbers were taken at the same time and place, each turned from the rig by `turn`. Nil if on its own. The lens of
        /// a rig's photos is exactly that of `guess`.
        var rig: Int?
        var turn = matrix_identity_float3x3
        /// If the rig is a fisheye photo, a guess of its lens, for the photo at the scale of `guess`. The same for all of a rig and lens.
        var fisheye: Fisheye?
        /// What the phone's sensors say, if one filmed it
        var sensed: Sensed?
    }

    public struct Result: Sendable {
        /// Which of the given photos `views` are, and the distortion of their lenses. The views' cameras are free of it.
        public var photos: [Int]
        public var distortions: [Distortion]
        /// Per view, the lens of the fisheye photo it is part of, if it is.
        public var fisheyes: [Fisheye?]
        /// Per view, what to multiply its light by so that all photos agree on colors.
        public var gains: [SIMD3<Float>]
        /// Per view, how many points hold it in place.
        public var support: [Int]
        /// The photos whose camera was found, in the given order.
        public var views: [ColmapScene.View]
        public var points: [ColmapScene.Point]
        /// Median distance in pixels between a detail and where its point projects.
        public var medianError: Float
        /// Photos whose camera was not found.
        public var leftOut: [LeftOut]
    }

    /// Error in pixels up to which an observation counts, and where the solver starts to doubt it, per round.
    private typealias Round = (limit: Float, scale: Double)
    private static let approximate: [Round] = [(40, 8), (12, 3), (5, 1.5)], exact: [Round] = [(5, 1.5), (3, 1), (2, 1)]
    private static let smallestAngle: Float = 1.5 * .pi / 180

    let gpu: GPU
    /// Seconds per part of the last call.
    public private(set) var timings: [(part: String, seconds: Double)] = []
    /// What was found along the way, for diagnosis.
    public private(set) var log: [String] = []

    public init(device: MTLDevice) throws { gpu = try GPU(device: device) }

    /// `points` are approximate too, and only decide which photos may show the same things.
    public func refine(_ views: [ColmapScene.View], points: [ColmapScene.Point], neighbors: Int = 24) throws -> Result {
        try refine(views.map(\.url), cameras: views.map(\.camera), pairs: Self.overlapping(views.map(\.camera), points.map(\.position), neighbors: neighbors))
    }

    /// Photos of one size and one lens without distortion.
    public func refine(_ urls: [URL], cameras: [Camera?], pairs: [(Int, Int)], matches: MatchCount = .fast, retries: Int = 1) throws -> Result {
        precondition(urls.count == cameras.count)
        guard let guess = cameras.compactMap({ $0 }).first else { throw GossamerError.scene("no photo has a camera to start from") }
        let photos = try PhotoSet(urls.map { try PhotoInfo($0) }, processor: ImageProcessor(gpu: gpu))
        return try refine(zip(urls, cameras).map { Shot(url: $0, start: $1, guess: guess) }, pairs: pairs, bends: false, count: matches, retries: retries) {
            try photos.resized(Array(urls.indices), longestSide: nil, $0)
        }
    }

    /// Photos without a camera are placed one group after another, from the points that already placed photos agree on.
    /// Only `pairs` of photos are compared. `load` passes on the photos at the size of their cameras, a few at a time.
    /// With `bends`, also finds how the lenses distort. Photos that end up apart from the rest are placed again up to `retries`
    /// times. `watch` sees the cameras and points as they improve.
    func refine(_ shots: [Shot], pairs: [(Int, Int)], bends: Bool, count: MatchCount = .fast, retries: Int = 1, progress report: @escaping (Double) throws -> Void = { _ in }, watch: (([Camera?], [ColmapScene.Point]) -> Void)? = nil,
                load: (([(photo: Int, image: PixelImage)]) throws -> Void) throws -> Void) throws -> Result {
        let urls = shots.map(\.url), sensed = shots.map(\.sensed), start = TurnGuide(sensed, shots.map(\.start)).corrected(shots.map(\.start)), lensOf = shots.map(\.lens), lensCount = lensOf.max()! + 1
        let isPosed = sensed.allSatisfy { $0?.pose != nil } // All know where they are from the start
        (timings, log) = ([], [])
        var clock = Date(), reached = 0.0
        func progress(_ share: Double) throws { // Placing photos again must not turn it back
            reached = max(reached, share)
            try report(reached)
        }
        func lap(_ part: String) {
            let seconds = Date().timeIntervalSince(clock)
            if let i = timings.firstIndex(where: { $0.part == part }) { timings[i].seconds += seconds } else { timings.append((part, seconds)) }
            clock = Date()
        }
        // Photos that are placed together, one per group for most
        var numbers: [Int: Int] = [:], groups: [[Int]] = [], own: [Int] = []
        for (i, shot) in shots.enumerated() {
            if let rig = shot.rig, let known = numbers[rig] { groups[known].append(i); own.append(known); continue }
            if let rig = shot.rig { numbers[rig] = groups.count }
            own.append(groups.count)
            groups.append([i])
        }
        let members = groups, groupOf = own, turns = shots.map(\.turn), isExact = (0..<lensCount).map { l in shots.contains { $0.lens == l && $0.rig != nil } }
        // Fisheye lenses, unlike the flat pictures cut from their photos, are solved for.
        let isFisheye = (0..<lensCount).map { l in shots.contains { $0.lens == l && $0.fisheye != nil } }
        var glass = groups.map { shots[$0[0]].fisheye }
        /// The camera of photo `i` if `camera` is that of `from`, in the same group.
        @Sendable func follow(_ i: Int, _ from: Int, _ camera: Camera) -> Camera {
            guard i != from else { return camera }
            let turn = turns[i] * turns[from].transpose, rows = (turn * simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2])).transpose
            var result = shots[i].guess // Of a rig, that is exact
            (result.rotation, result.translation) = ((rows[0], rows[1], rows[2]), turn * camera.translation)
            return result
        }
        /// The camera of the whole fisheye photo that `i` is part of, but for its lens, and back.
        @Sendable func unturned(_ i: Int, _ camera: Camera) -> Camera {
            let back = turns[i].transpose, rows = (back * simd_float3x3(rows: [camera.rotation.0, camera.rotation.1, camera.rotation.2])).transpose
            var result = camera
            (result.rotation, result.translation) = ((rows[0], rows[1], rows[2]), back * camera.translation)
            return result
        }
        @Sendable func turned(_ i: Int, _ whole: Camera) -> Camera {
            let rows = (turns[i] * simd_float3x3(rows: [whole.rotation.0, whole.rotation.1, whole.rotation.2])).transpose
            var result = shots[i].guess
            (result.rotation, result.translation) = ((rows[0], rows[1], rows[2]), turns[i] * whole.translation)
            return result
        }
        let given = start.compactMap { $0 }
        guard !given.isEmpty else { throw GossamerError.scene("no photo has a camera to start from") }
        // What is known about each lens: focal lengths, distortion, and whether any camera confirmed them.
        var templates = shots.map(\.guess), distortions = [Distortion](repeating: Distortion(), count: lensCount)
        var isKnown = [Bool](repeating: false, count: lensCount), canBend = isExact.map { bends && !$0 }
        /// Photos not placed yet get what the others of their lens have in common. Those of unknown lenses get a focal length
        /// that is off from the guess as much as the known ones are.
        func setTemplates(_ cameras: [Camera?]) {
            var ratios: [SIMD2<Float>] = []
            for l in 0..<lensCount {
                let own = shots.indices.filter { lensOf[$0] == l }, focals = own.compactMap { cameras[$0]?.focal }
                isKnown[l] = !focals.isEmpty || isExact[l]
                guard let first = own.first, !focals.isEmpty, !isExact[l] else { continue }
                let focal = focals.reduce(.zero, +) / Float(focals.count)
                ratios.append(focal / shots[first].guess.focal)
                let center = own.compactMap { cameras[$0]?.center }.reduce(.zero, +) / Float(focals.count)
                for i in own { (templates[i].focal, templates[i].center) = (focal, cameras[i]?.center ?? center) }
            }
            let ratio = ratios.reduce(.zero, +) / Float(max(ratios.count, 1))
            for i in shots.indices where !isKnown[lensOf[i]] { templates[i].focal = shots[i].guess.focal * ratio }
            for l in 0..<lensCount where isFisheye[l] { // Photos yet to be placed get what the others have
                let own = members.indices.filter { lensOf[members[$0][0]] == l }, done = own.filter { cameras[members[$0][0]] != nil }
                guard let first = done.first, var usual = glass[first] else { continue }
                usual.center = done.map { glass[$0]!.center }.reduce(.zero, +) / Float(done.count)
                for g in own where cameras[members[g][0]] == nil { glass[g] = usual }
            }
        }
        setTemplates(start)

        var features: [Features] = []
        let finder = try FeatureFinder(gpu: gpu)
        try load { batch in
            try progress(0.2 * Double(features.count) / Double(shots.count))
            features += try finder.find(batch.map(\.image), limit: count.details)
        }
        precondition(features.count == shots.count)
        // From here on, details of fisheye photos are where they are in the whole photo. Those at its edge are not real.
        for i in shots.indices {
            guard let lens = shots[i].fisheye else { continue }
            let camera = shots[i].guess, back = turns[i].transpose, all = features[i]
            func ray(_ k: Int) -> SIMD3<Float> { back * SIMD3((all.positions[k] - camera.center) / camera.focal, 1) }
            let real = all.positions.indices.filter { lens.sees(ray($0), margin: 2 + 3 * all.scales[$0]) }
            features[i] = Features(positions: real.map { lens.project(ray($0)) }, scales: real.map { all.scales[$0] }, colors: real.map { all.colors[$0] },
                                   descriptors: real.flatMap { all.descriptors[$0 * Features.descriptorSize..<($0 + 1) * Features.descriptorSize] })
        }
        gpu.forget()
        lap("features")
        let raw = try FeatureMatcher(gpu: gpu, features: features).match(pairs) { try progress(0.2 + 0.4 * $0) }
        gpu.forget()
        lap("matching")

        /// Where the flat picture `i` shows what a fisheye photo shows at `p`.
        @Sendable func flat(_ p: SIMD2<Float>, _ i: Int, _ lens: Fisheye) -> SIMD2<Float> {
            let d = turns[i] * lens.ray(p), camera = shots[i].guess
            return SIMD2(d.x, d.y) / max(d.z, 1e-3) * camera.focal + camera.center
        }

        /// Where the features would be without distortion. Everything but the solver works with these.
        var ideal = features.map(\.positions)
        func straighten() throws {
            let now = distortions, lenses = templates, all = features, wide = glass
            ideal = try concurrentMap(all.count) { i in
                if let lens = wide[groupOf[i]] { return all[i].positions.map { flat($0, i, lens) } }
                let d = now[lensOf[i]], c = lenses[i]
                return d == Distortion() ? all[i].positions : all[i].positions.map { d.undo(($0 - c.center) / c.focal) * c.focal + c.center }
            }
        }
        /// Moves the observations of `tracks` along.
        func follow(_ tracks: inout [Track]) {
            for t in tracks.indices { for o in tracks[t].observations.indices {
                tracks[t].observations[o].position = ideal[tracks[t].observations[o].photo][tracks[t].observations[o].feature]
            } }
        }

        let allFeatures = features
        var cameras = start, matches = [[FeatureMatcher.Match]?](repeating: nil, count: pairs.count)
        /// Checks the pairs that have cameras by now, and joins their matches.
        func connect() throws -> [Track] {
            let now = cameras, features = ideal, open = pairs.indices.filter { matches[$0] == nil && now[pairs[$0].0] != nil && now[pairs[$0].1] != nil }
            let checked = try concurrentMap(open.count) { k -> [FeatureMatcher.Match] in
                let i = open[k], (a, b) = pairs[i]
                return PairGeometry.inliers(raw[i].map { features[a][$0.a] }, raw[i].map { features[b][$0.b] }, from: now[a]!, to: now[b]!)
                    .map { raw[i][$0] }
            }
            for (i, kept) in zip(open, checked) { matches[i] = kept }
            let used = pairs.indices.filter { !(matches[$0] ?? []).isEmpty }
            return Self.tracks(allFeatures, ideal, used.map { pairs[$0] }, used.map { matches[$0]! })
        }
        var points: [ColmapScene.Point] = [] // As last solved, to look at
        func solve(_ tracks: inout [Track], _ rounds: [Round], iterations: Int = 30, until: Double = 1e-4, shifts: Bool = false, share: ClosedRange<Double>) throws {
            for (k, round) in rounds.enumerated() {
                let placed = cameras.indices.filter { cameras[$0] != nil }, now = cameras
                let found = try Self.triangulate(tracks, now, limit: round.limit).compactMap { $0 }
                let solved = Self.useful(found)
                guard solved.count >= 50 else { throw GossamerError.scene("Gossamer couldn't work out where these photos were taken. Take more of them, with a small step between one and the next, so that each shows most of what the one before does") }
                var numbers = [Int](repeating: 0, count: cameras.count)
                // The solver sees fisheye photos whole.
                var solvedAs: [Int] = [], seen: [Int: Int] = [:]
                for i in placed {
                    if glass[groupOf[i]] != nil, let known = seen[groupOf[i]] { numbers[i] = known; continue }
                    (numbers[i], seen[groupOf[i]]) = (solvedAs.count, solvedAs.count)
                    solvedAs.append(i)
                }
                let given = solvedAs.map { i -> Camera in
                    guard let lens = glass[groupOf[i]] else { return cameras[i]! }
                    var whole = unturned(i, cameras[i]!)
                    (whole.focal, whole.center, whole.width, whole.height) = (lens.focal, lens.center, lens.width, lens.height)
                    return whole
                }
                var rigNumbers: [Int: Int] = [:]
                let rigs = solvedAs.map { i -> Int in
                    if let known = rigNumbers[groupOf[i]] { return known }
                    rigNumbers[groupOf[i]] = rigNumbers.count
                    return rigNumbers.count - 1
                }
                let renumbered = solved.map { Track(observations: $0.0.observations.map { var o = $0; o.position = features[o.photo].positions[o.feature]; o.photo = numbers[o.photo]; return o }) }
                var solver = BundleAdjuster(cameras: given, lenses: solvedAs.map { lensOf[$0] }, distortions: distortions, bends: zip(canBend, isFisheye).map { $0 || $1 }, shifts: shifts, isExact: zip(isExact, isFisheye).map { $0 && !$1 },
                                            isFisheye: isFisheye, rigs: rigs, turns: solvedAs.map { glass[groupOf[$0]] == nil ? turns[$0] : matrix_identity_float3x3 }, points: solved.map(\.1), tracks: renumbered)
                let length = (share.upperBound - share.lowerBound) / Double(rounds.count)
                try solver.solve(scale: round.scale, iterations: iterations, until: until) { try progress(share.lowerBound + length * (Double(k) + $0)) }
                for (i, camera) in zip(solvedAs, solver.cameras) {
                    guard glass[groupOf[i]] != nil else { cameras[i] = camera; continue }
                    (glass[groupOf[i]]!.focal, glass[groupOf[i]]!.center, glass[groupOf[i]]!.distortion) = (camera.focal, camera.center, solver.distortions[lensOf[i]])
                    for j in members[groupOf[i]] { cameras[j] = turned(j, camera) }
                }
                for l in Set(placed.map { lensOf[$0] }) { distortions[l] = solver.distortions[l] }
                setTemplates(cameras)
                try straighten()
                follow(&tracks)
                points = zip(solved, solver.points).map { track, position in
                    .init(position: position, color: SIMD3<UInt8>(track.0.observations.map { SIMD3<Float>($0.color) }.reduce(.zero, +) / Float(track.0.observations.count)))
                }
                watch?(cameras, points)
                log.append(String(format: "%d photos within %.0f px: %d points, %d observations, focal %.1f %.1f, distortion %.4f %.4f", placed.count, round.limit, solved.count,
                                  renumbered.map(\.observations.count).reduce(0, +), cameras[placed[0]]!.focal.x, cameras[placed[0]]!.focal.y,
                                  distortions[lensOf[placed[0]]].k1, distortions[lensOf[placed[0]]].k2))
            }
        }

        /// Takes back cameras that are not firmly tied to the largest set, whose position in it would be a guess. With
        /// `keepsGroups`, other sets that hold together by themselves stay too, for photos yet to be placed may tie them in.
        func release(_ tracks: [Track], limit: Float, keepsGroups: Bool) throws -> Int {
            let now = cameras
            let solved = try Self.triangulate(tracks, now, limit: limit).compactMap { $0.map { Array(Set($0.0.observations.map { groupOf[$0.photo] })) } }
            let groups = Self.rigidGroups(members.count, solved), firm = (keepsGroups ? groups : Array(groups.prefix(1))).reduce(into: Set<Int>()) { $0.formUnion($1) }
            let loose = cameras.indices.filter { cameras[$0] != nil && !firm.contains(groupOf[$0]) }
            for i in loose { cameras[i] = nil }
            if !loose.isEmpty { for i in pairs.indices where cameras[pairs[i].0] == nil || cameras[pairs[i].1] == nil { matches[i] = nil } }
            return loose.count
        }

        /// Moves parts that share next to nothing with the largest one to where the phone says they are, seen from it. Nothing else holds them there.
        func arrange(_ tracks: [Track]) throws {
            let now = cameras, solved = try Self.triangulate(tracks, now, limit: 2).compactMap { $0.map { Set($0.0.observations.map { groupOf[$0.photo] }) } }
            let groups = Self.rigidGroups(members.count, solved.map(Array.init))
            func fromPhone(_ group: Set<Int>) -> Similarity? {
                Similarity(moving: cameras.indices.compactMap { i in group.contains(groupOf[i]) ? start[i].flatMap { s in now[i].map { (s, $0) } } : nil })
            }
            guard groups.count > 1, let main = fromPhone(groups[0]) else { return }
            for group in groups.dropFirst() where solved.count(where: { !$0.isDisjoint(with: groups[0]) && !$0.isDisjoint(with: group) }) < 10 {
                guard let own = fromPhone(group) else { continue }
                let turn = own.rotation.inverse, back = Similarity(scale: 1 / own.scale, rotation: turn, translation: -turn.act(own.translation) / own.scale)
                for i in cameras.indices where group.contains(groupOf[i]) { cameras[i] = now[i].map { main.applied(to: back.applied(to: $0)) } }
                log.append("put \(group.count) photos where the phone says")
            }
        }

        for i in cameras.indices where cameras[i] != nil { cameras[i]!.focal = templates[i].focal }
        if bends {
            // A wrong guess here loses the matches near the edges, which show the distortion best. So try a few on some pairs.
            for l in 0..<lensCount where !isExact[l] {
                let own = pairs.indices.filter { lensOf[pairs[$0].0] == l && lensOf[pairs[$0].1] == l && cameras[pairs[$0].0] != nil && cameras[pairs[$0].1] != nil }
                    .sorted { raw[$0].count > raw[$1].count }.prefix(60)
                guard own.count >= 5 else { continue }
                let now = cameras, tried = Array(own)
                let counts = try [Float(0), -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2].map { k1 -> (k1: Float, kept: Int) in
                    let d = Distortion(k1: k1)
                    @Sendable func straight(_ p: SIMD2<Float>, _ c: Camera) -> SIMD2<Float> { d.undo((p - c.center) / c.focal) * c.focal + c.center }
                    return (k1, try concurrentMap(tried.count) { k in
                        let i = tried[k], (a, b) = pairs[i], (ca, cb) = (now[a]!, now[b]!)
                        return PairGeometry.inliers(raw[i].map { straight(allFeatures[a].positions[$0.a], ca) }, raw[i].map { straight(allFeatures[b].positions[$0.b], cb) }, from: ca, to: cb).count
                    }.reduce(0, +))
                }
                let best = counts.max { $0.kept < $1.kept }!
                log.append("matches kept per k1: " + counts.map { "\($0.k1): \($0.kept)" }.joined(separator: ", "))
                if best.kept * 20 > counts[0].kept * 21 { distortions[l].k1 = best.k1 }
            }
            for l in 0..<lensCount where isFisheye[l] { // How much the lens shows is only a guess too
                let own = pairs.indices.filter { lensOf[pairs[$0].0] == l && lensOf[pairs[$0].1] == l && cameras[pairs[$0].0] != nil && cameras[pairs[$0].1] != nil }
                    .sorted { raw[$0].count > raw[$1].count }.prefix(80)
                guard own.count >= 5 else { continue }
                let now = cameras, tried = Array(own), wide = glass
                let counts = try [Float(1), 0.65, 0.72, 0.8, 0.9, 1.1, 1.22, 1.35].map { zoom -> (zoom: Float, kept: Int) in
                    @Sendable func straight(_ p: SIMD2<Float>, _ i: Int) -> SIMD2<Float> { var lens = wide[groupOf[i]]!; lens.focal *= zoom; return flat(p, i, lens) }
                    return (zoom, try concurrentMap(tried.count) { k in
                        let i = tried[k], (a, b) = pairs[i]
                        return PairGeometry.inliers(raw[i].map { straight(allFeatures[a].positions[$0.a], a) }, raw[i].map { straight(allFeatures[b].positions[$0.b], b) }, from: now[a]!, to: now[b]!).count
                    }.reduce(0, +))
                }
                let best = counts.max { $0.kept < $1.kept }!
                log.append("matches kept per fisheye focal length: " + counts.map { "\($0.zoom): \($0.kept)" }.joined(separator: ", "))
                if best.kept * 50 > counts[0].kept * 51 { for g in glass.indices where lensOf[members[g][0]] == l { glass[g]!.focal *= best.zoom } }
            }
            try straighten()
        }
        var tracks = try connect()
        log.append("\(features.map(\.count).reduce(0, +) / urls.count) features per photo, \(pairs.count) pairs")
        // With all photos in it, this is most of the work. What follows makes it exact.
        let rough = isPosed && shots.count > 30 ? 5 : 30
        try solve(&tracks, Self.approximate, iterations: rough, share: 0.6...0.62)
        if bends {
            // Correcting less than half a pixel would only blur the photos.
            for l in 0..<lensCount where isKnown[l] && !isFisheye[l] {
                let camera = templates[lensOf.firstIndex(of: l)!], shift = distortions[l].largestShift(camera)
                log.append(String(format: "lens %d bends by up to %.1f px", l, shift))
                if shift < 0.5 { (distortions[l], canBend[l]) = (Distortion(), false) }
            }
            try straighten()
            for i in matches.indices { matches[i] = nil } // More hold now that the lens is known
            tracks = try connect()
            try solve(&tracks, [(12, 3), (5, 1.5)], iterations: rough, share: 0.62...0.64)
        }
        let loose = try release(tracks, limit: 5, keepsGroups: true)
        log.append("kept \(given.count - loose) of \(given.count) given cameras")
        if loose > 0 {
            tracks = try connect()
            try solve(&tracks, [(5, 1.5)], share: 0.64...0.65)
        }
        lap("first solve")

        /// Where the points of `tracks` put each group of photos, as the camera of its first one, and how many of its details agree. Nil if unknown,
        /// or clearly right already.
        func locate(_ wanted: [Int], _ tracks: [Track]) throws -> [(camera: Camera, details: Int, moved: Bool)?] {
            let now = cameras, lenses = templates, isSure = isKnown, places = ideal
            let solved = try Self.triangulate(tracks, now, limit: 4)
            var known = features.map { [SIMD3<Float>?](repeating: nil, count: $0.count) }
            for case let (track, position)? in solved { for o in track.observations { known[o.photo][o.feature] = position } }
            let points = known, guide = TurnGuide(sensed, now)
            return try concurrentMap(wanted.count) { k in
                struct View { var photo: Int; var world: [SIMD3<Float>] = [], positions: [SIMD2<Float>] = [], details: [Int] = [] }
                let group = members[wanted[k]], first = group[0]
                let views = group.map { photo -> View in
                    var view = View(photo: photo)
                    for (i, pair) in pairs.enumerated() where pair.0 == photo || pair.1 == photo {
                        let other = pair.0 == photo ? pair.1 : pair.0
                        for m in raw[i] {
                            let (own, theirs) = pair.0 == photo ? (m.a, m.b) : (m.b, m.a)
                            if let p = points[other][theirs] { view.world.append(p); view.positions.append(places[photo][own]); view.details.append(own) }
                        }
                    }
                    return view
                }
                /// Per view, the matches that `camera`, that of the first photo, explains.
                func agreeing(_ camera: Camera, _ limit: Float) -> [[Int]] {
                    views.map { v in let c = follow(v.photo, first, camera); return v.world.indices.filter { Self.error(c, v.world[$0], v.positions[$0]) < limit } }
                }
                // No other place can win against a camera that already explains most of the matches.
                let current = now[first].map { agreeing($0, 12) }
                if let current, current.map(\.count).reduce(0, +) * 2 > views.map(\.world.count).reduce(0, +) { return nil }
                var found: (camera: Camera, inliers: [[Int]])?
                for v in views {
                    var own = CameraPlacement.place(lenses[v.photo], points: v.world, positions: v.positions)
                    if !isSure[lensOf[v.photo]] { // The focal length is a guess, so try others
                        for step in [-4, -3, -2, -1, 1, 2, 3, 4] {
                            var other = lenses[v.photo]
                            other.focal *= exp2(Float(step) / 4)
                            if let result = CameraPlacement.place(other, points: v.world, positions: v.positions), result.inliers.count > own?.inliers.count ?? 0 { own = result }
                        }
                    }
                    // Things can look alike elsewhere too, but the phone knows which way it was turned.
                    if let result = own, let off = guide.error(of: v.photo, result.camera), off > 15 { own = nil }
                    if own == nil, isSure[lensOf[v.photo]], let turn = guide.turn(of: v.photo) { own = CameraPlacement.place(lenses[v.photo], turned: turn, points: v.world, positions: v.positions) }
                    guard let own else { continue }
                    let camera = follow(first, v.photo, own.camera), inliers = views.count == 1 ? [own.inliers] : agreeing(camera, 4)
                    if inliers.map(\.count).reduce(0, +) > found?.inliers.map(\.count).reduce(0, +) ?? 0 { found = (camera, inliers) }
                }
                guard let result = found, Self.turnedAway(first, result.camera, start, now) < 45 else { return nil }
                // A detail matched in many photos is still only one piece of evidence.
                let details = zip(views, result.inliers).map { v, inliers in Set(inliers.map { v.details[$0] }).count }.reduce(0, +)
                let total = result.inliers.map(\.count).reduce(0, +), kept = current.map { zip($0, result.inliers).map { Set($0).intersection($1).count }.reduce(0, +) } ?? 0
                return (result.camera, details, kept * 2 < total)
            }
        }
        func place(_ group: Int, _ camera: Camera) { for i in members[group] { cameras[i] = follow(i, members[group][0], camera) } }

        func placedCount() -> Int { cameras.count { $0 != nil } }
        /// Places the photos without a camera, then solves for all, and takes back those that are not tied to the rest. Returns
        /// how many those are. Does nothing if there are no more than `known` cameras after placing.
        func place(beyond known: Int? = nil) throws -> Int {
            // Things can look alike from opposite sides, and a few dozen matches may agree on the wrong one. True neighbors share
            // many more, so photos with the most go first, and starting cameras veto what contradicts them.
            var unsolved = 0, changed = loose
            while cameras.contains(where: { $0 == nil }) {
                let open = members.indices.filter { cameras[members[$0][0]] == nil }
                let done = 0.65 + 0.15 * (1 - Double(open.count) / Double(members.count))
                try progress(done)
                let found = try locate(open, tracks)
                guard let fewest = [200, 100, 50, 25].first(where: { least in found.contains { ($0?.details ?? 0) >= least } }) else { break }
                var count = 0, isNew = false
                for (i, result) in zip(open, found) {
                    if let result, result.details >= fewest { place(i, result.camera); count += 1; isNew = isNew || !isKnown[lensOf[members[i][0]]] }
                }
                log.append("placed \(count) of \(open.count) photos, with at least \(fewest) points each")
                unsolved += count
                changed += count
                if isNew { // Photos of a new lens must agree on one focal length first
                    setTemplates(cameras)
                    for i in cameras.indices where cameras[i] != nil { cameras[i]!.focal = templates[i].focal }
                }
                watch?(cameras, points)
                tracks = try connect()
                // Solving again is only worth its time once enough has changed.
                if unsolved * 5 > members.count || isNew, cameras.contains(where: { $0 == nil }) {
                    try solve(&tracks, [(8, 2)], iterations: 10, share: done...done)
                    unsolved = 0
                }
            }
            // The first photos had little to go by, and may have settled in the wrong place. Now their true neighbors are known.
            let settled = members.indices.filter { cameras[members[$0][0]] != nil }
            var corrected = Set<Int>()
            for (i, result) in zip(settled, try locate(settled, tracks)) {
                if let result, result.moved, result.details >= 50 { place(i, result.camera); corrected.formUnion(members[i]) }
            }
            changed += corrected.count
            if !corrected.isEmpty {
                log.append("moved \(corrected.count) photos to where their neighbors put them")
                for i in pairs.indices where corrected.contains(pairs[i].0) || corrected.contains(pairs[i].1) { matches[i] = nil }
                tracks = try connect()
            }
            lap("placing")
            if let known, placedCount() <= known { return 0 }
            try progress(0.8)
            // Where two stretches of photos disagree, points keep only the larger half of their observations, and what could pull
            // the stretches together is lost. So start over with all matches and a wide limit.
            // Where the phone's poses held, all were solved together already.
            if !isPosed || changed * 10 > shots.count {
                for i in matches.indices { matches[i] = nil }
                tracks = try connect()
                try solve(&tracks, [(40, 8), (12, 3)], iterations: 15, shifts: true, share: 0.8...0.88)
            }
            // Each round starts where the last one ended, so only the last needs to settle.
            try solve(&tracks, Array(Self.exact.dropLast()), shifts: true, share: 0.88...0.95)
            try solve(&tracks, Array(Self.exact.suffix(1)), until: 1e-5, shifts: true, share: 0.95...1)
            let turns = cameras.indices.filter { start[$0] != nil && cameras[$0] != nil }.map { Self.turnedAway($0, cameras[$0]!, start, cameras) }
            if let worst = turns.max() { log.append(String(format: "turned from the starting cameras by %.1f median, %.1f max degrees", PoseComparison.median(turns), worst)) }
            // The phone knows where parts are that see too little of each other.
            let dropped = try release(tracks, limit: 2, keepsGroups: isPosed)
            if dropped > 0 {
                log.append("released \(dropped) photos")
                tracks = try connect()
            }
            if isPosed { try arrange(tracks) }
            lap("last solve")
            return dropped
        }
        var dropped = try place()
        // Two sets of photos may each be right by themselves, but not where one is in the other. Then nothing between them
        // fits. Now that only the larger one is left, the rest can find their places in it.
        for _ in 0..<retries where dropped > 0 {
            let before = (cameras, distortions, templates, isKnown, ideal, matches, tracks, glass), count = placedCount()
            dropped = try place(beyond: count)
            log.append("placed again: \(count) photos before, \(placedCount()) now")
            if placedCount() <= count {
                (cameras, distortions, templates, isKnown, ideal, matches, tracks, glass) = before
                break
            }
        }

        let final = cameras
        let guide = TurnGuide(shots.map(\.sensed), final), off = final.indices.compactMap { i in final[i].flatMap { guide.error(of: i, $0) } }.sorted()
        if !off.isEmpty { log.append(String(format: "turned otherwise than the phone says: %.2f median, %.2f at 90%%, %.1f max degrees, of %d photos", off[off.count / 2], off[off.count * 9 / 10], off.last!, off.count)) }
        let found = try Self.triangulate(tracks, final, limit: 2).compactMap { $0 }
        let placed = urls.indices.filter { final[$0] != nil }
        let shared = ColorMatch.gains(members.count, found.map { Track(observations: $0.0.observations.map { var o = $0; o.photo = groupOf[o.photo]; return o }) })
        let gains = groupOf.map { shared[$0] }
        var support = [Int](repeating: 0, count: cameras.count)
        var output: [ColmapScene.Point] = [], errors: [Float] = [], depths: [Float] = []
        for (track, position) in found {
            var color = SIMD3<Float>.zero
            for o in track.observations {
                errors.append(Self.error(final[o.photo]!, position, o.position))
                depths.append(simd_dot(final[o.photo]!.rotation.2, position) + final[o.photo]!.translation.z)
                color += ColorMatch.apply(gains[o.photo], to: SIMD3<Float>(o.color))
                support[o.photo] += 1
            }
            output.append(.init(position: position, color: SIMD3<UInt8>(color / Float(track.observations.count))))
        }
        // Distances have no unit. Putting the median point 5 units away suits the trainer's near plane.
        let unit = Similarity(scale: 5 / PoseComparison.median(depths), rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
        for i in output.indices { output[i].position = unit.applied(to: output[i].position) }
        lap("last solve")
        // Parts of one photo hold each other in place.
        for group in members where group.count > 1 { let all = group.map { support[$0] }.reduce(0, +); for i in group { support[i] = all } }
        return Result(photos: placed, distortions: placed.map { isFisheye[lensOf[$0]] ? Distortion() : distortions[lensOf[$0]] }, fisheyes: placed.map { glass[groupOf[$0]] }, gains: placed.map { gains[$0] }, support: placed.map { support[$0] }, views: placed.map { .init(url: urls[$0], camera: unit.applied(to: final[$0]!)) }, points: output,
                      medianError: PoseComparison.median(errors), leftOut: Self.explain(Set(urls.indices).subtracting(placed).sorted(), details: features.map(\.count), pairs: pairs, matches: raw.map(\.count)))
    }

    /// `details` counts those found per photo, `matches` those that look alike per pair.
    static func explain(_ leftOut: [Int], details: [Int], pairs: [(Int, Int)], matches: [Int]) -> [LeftOut] {
        guard !leftOut.isEmpty else { return [] }
        let usual = details.sorted()[details.count / 2], missing = Set(leftOut)
        return leftOut.map { photo in
            var placed = 0, others = 0 // The most in common with one photo of each kind
            for (pair, count) in zip(pairs, matches) where pair.0 == photo || pair.1 == photo {
                if missing.contains(pair.0 == photo ? pair.1 : pair.0) { others = max(others, count) } else { placed = max(placed, count) }
            }
            // Even photos of different places have a few details that look alike.
            let reason: LeftOut.Reason = details[photo] < max(100, usual / 8) ? .noDetail : max(placed, others) < 30 ? .noMatches : others > 2 * placed ? .onlyMatchesLeftOut : .unclear
            return LeftOut(photo: photo, reason: reason)
        }
    }

    /// Pairs each photo with the ones whose embeddings point in the most similar direction. Photos in `core`, which start
    /// with a camera, are also paired with the most similar ones among themselves. Those with the same number in `apart` never are.
    public static func similar(_ embeddings: [[Float]], core: [Int] = [], neighbors: Int = 24, apart: [Int?]? = nil) -> [(Int, Int)] {
        let unit = embeddings.map { e -> [Float] in
            let length = e.reduce(0) { $0 + $1 * $1 }.squareRoot()
            return e.map { $0 / length }
        }
        let n = unit.count, inCore = Set(core)
        let chosen = try! concurrentMap(n) { i -> [Int] in
            let scores = (0..<n).map { j -> Float in
                var sum: Float = 0
                for k in unit[i].indices { sum += unit[i][k] * unit[j][k] }
                return sum
            }
            let ranked = (0..<n).filter { $0 != i && (apart?[i] == nil || apart![i] != apart![$0]) }.sorted { scores[$0] > scores[$1] }
            return Array(ranked.prefix(neighbors)) + (inCore.contains(i) ? ranked.filter(inCore.contains).prefix(neighbors) : [])
        }
        return pairs(chosen)
    }

    /// Partners per photo as a list of pairs without repeats.
    private static func pairs(_ chosen: [[Int]]) -> [(Int, Int)] {
        var pairs = Set<SIMD2<Int>>()
        for (i, list) in chosen.enumerated() { for j in list { pairs.insert(SIMD2(min(i, j), max(i, j))) } }
        return pairs.map { ($0.x, $0.y) }.sorted { $0 < $1 }
    }

    /// Pairs of photos that look at the same points from similar directions: each photo's best matches, and some with more
    /// distance between the cameras, which hold the scene together. The points may leave out the background, so photos
    /// without enough partners also get those that look in the most similar direction.
    static func overlapping(_ cameras: [Camera], _ points: [SIMD3<Float>], neighbors: Int) -> [(Int, Int)] {
        var random = SeededRandom(state: 0)
        let sample = Array(points.shuffled(using: &random).prefix(3000))
        // Unit vectors from the point to each camera that has it in view.
        let rays = cameras.map { camera in
            sample.map { p -> SIMD3<Float>? in
                let at = camera.project(p)
                guard let at, at.x > 0, at.y > 0, at.x < Float(camera.width), at.y < Float(camera.height) else { return nil }
                return simd_normalize(camera.position - p)
            }
        }
        let n = cameras.count, smallest = cos(Float(40) * .pi / 180)
        let chosen = try! concurrentMap(n) { i -> [Int] in
            let ranked = (0..<n).filter { $0 != i }.map { j -> (Int, Int) in
                var shared = 0
                for k in sample.indices { if let a = rays[i][k], let b = rays[j][k], simd_dot(a, b) > smallest { shared += 1 } }
                return (j, shared)
            }.filter { $0.1 > sample.count / 50 }.sorted { $0.1 > $1.1 }.map(\.0)
            let near = ranked.prefix(neighbors / 2), far = ranked.dropFirst(neighbors / 2), spread = min(neighbors - neighbors / 2, far.count)
            let shared = near + (0..<spread).map { far[far.startIndex + $0 * far.count / spread] }
            let alike = (0..<n).filter { $0 != i && !shared.contains($0) }.map { ($0, simd_dot(cameras[i].rotation.2, cameras[$0].rotation.2)) }
                .filter { $0.1 > smallest }.sorted { $0.1 > $1.1 }
            return shared + alike.prefix(neighbors - shared.count).map(\.0)
        }
        return pairs(chosen)
    }

    /// Median difference in degrees between how a photo is turned from the others in `cameras`, and in `start`.
    private static func turnedAway(_ photo: Int, _ camera: Camera, _ start: [Camera?], _ cameras: [Camera?]) -> Float {
        guard let before = start[photo] else { return 0 }
        let angles = cameras.indices.compactMap { i -> Float? in
            guard i != photo, let a = start[i], let b = cameras[i] else { return nil }
            let r = simd_quatd((before.matrix * a.matrix.transpose).transpose * (camera.matrix * b.matrix.transpose))
            return Float(2 * atan2(simd_length(r.imag), abs(r.real)) * 180 / .pi)
        }
        return angles.isEmpty ? 0 : PoseComparison.median(angles)
    }

    /// Points in three or more photos tell the solver most. Points in two are left out to save time, except between photos
    /// that share few of the others: where photos are sparse, those may be all that ties two parts of the scene together.
    private static func useful(_ points: [(Track, SIMD3<Float>)]) -> [(Track, SIMD3<Float>)] {
        let n = (points.lazy.flatMap(\.0.observations).map(\.photo).max() ?? 0) + 1
        var shared = [Int32](repeating: 0, count: n * n) // Per pair of photos, lower number first
        for (track, _) in points where track.observations.count >= 3 {
            for a in track.observations { for b in track.observations where a.photo < b.photo { shared[a.photo * n + b.photo] += 1 } }
        }
        return points.filter { track, _ in
            let o = track.observations
            return o.count >= 3 || shared[min(o[0].photo, o[1].photo) * n + max(o[0].photo, o[1].photo)] < 50
        }
    }

    /// Sets of photos that hold together, largest first: each photo sees at least 20 points that two others in the set also
    /// see. `points` lists the photos that see each point.
    static func rigidGroups(_ count: Int, _ points: [[Int]], shared: Int = 20) -> [Set<Int>] {
        var seen = [[Int]](repeating: [], count: count)
        for (p, photos) in points.enumerated() { for photo in photos { seen[photo].append(p) } }
        var groups: [Set<Int>] = [], tried = Set<Int>()
        // Start from the photo that sees most, with the one it shares most points with.
        for start in (0..<count).sorted(by: { seen[$0].count > seen[$1].count }) where !tried.contains(start) {
            var common = [Int](repeating: 0, count: count)
            for p in seen[start] { for photo in points[p] where photo != start { common[photo] += 1 } }
            guard let partner = common.indices.max(by: { common[$0] < common[$1] }), common[partner] >= shared else { continue }
            var set = Set<Int>(), views = [Int](repeating: 0, count: points.count), fixed = [Int](repeating: 0, count: count), next = [start, partner]
            while let photo = next.popLast() {
                guard set.insert(photo).inserted else { continue }
                for p in seen[photo] {
                    views[p] += 1
                    guard views[p] == 2 else { continue }
                    for other in points[p] where !set.contains(other) {
                        fixed[other] += 1
                        if fixed[other] == shared { next.append(other) }
                    }
                }
            }
            tried.formUnion(set)
            if set.count >= 3 { groups.append(set) }
        }
        return groups.sorted { $0.count > $1.count }
    }

    /// Joins matches into tracks, most similar first, and never puts two features of one photo in a track.
    static func tracks(_ features: [Features], _ positions: [[SIMD2<Float>]], _ pairs: [(Int, Int)], _ matches: [[FeatureMatcher.Match]]) -> [Track] {
        // Features are numbered through all photos.
        var offsets = [0], photo: [Int32] = []
        for (i, f) in features.enumerated() {
            offsets.append(offsets.last! + f.count)
            photo.append(contentsOf: repeatElement(Int32(i), count: f.count))
        }
        var links: [(angle: Float, a: Int32, b: Int32)] = []
        links.reserveCapacity(matches.reduce(0) { $0 + $1.count })
        for (pair, list) in zip(pairs, matches) { for m in list { links.append((m.angle, Int32(offsets[pair.0] + m.a), Int32(offsets[pair.1] + m.b))) } }
        links.sort { $0.angle < $1.angle }
        // A track is a chain that starts at its root. Chains are joined in place, for there are millions of links.
        let n = offsets.last!
        var parent = Array(0..<Int32(n)), last = parent, next = [Int32](repeating: -1, count: n), length = [Int32](repeating: 1, count: n)
        func root(_ i: Int32) -> Int32 {
            var i = i
            while parent[Int(i)] != i { parent[Int(i)] = parent[Int(parent[Int(i)])]; i = parent[Int(i)] }
            return i
        }
        func sharePhoto(_ a: Int32, _ b: Int32) -> Bool {
            var i = a
            while i >= 0 {
                var j = b
                while j >= 0 { if photo[Int(i)] == photo[Int(j)] { return true }; j = next[Int(j)] }
                i = next[Int(i)]
            }
            return false
        }
        for link in links {
            var a = root(link.a), b = root(link.b)
            guard a != b, !sharePhoto(a, b) else { continue }
            if length[Int(a)] < length[Int(b)] { swap(&a, &b) }
            parent[Int(b)] = a
            next[Int(last[Int(a)])] = b
            last[Int(a)] = last[Int(b)]
            length[Int(a)] += length[Int(b)]
        }
        return (0..<n).lazy.filter { parent[$0] == $0 && next[$0] >= 0 }.map { start in
            var track = Track(observations: []), i = Int32(start)
            track.observations.reserveCapacity(Int(length[start]))
            while i >= 0 {
                let p = Int(photo[Int(i)]), feature = Int(i) - offsets[p]
                track.observations.append(.init(photo: p, position: positions[p][feature], color: features[p].colors[feature], feature: feature))
                i = next[Int(i)]
            }
            return track
        }
    }

    static func error(_ c: Camera, _ p: SIMD3<Float>, _ at: SIMD2<Float>) -> Float { c.project(p).map { simd_distance($0, at) } ?? .infinity }

    /// Per track, the point most observations agree on, with only those observations. Nil if the rays are nearly parallel.
    static func triangulate(_ tracks: [Track], _ cameras: [Camera?], limit: Float) throws -> [(Track, SIMD3<Float>)?] {
        let chunks = min(64, tracks.count)
        return try concurrentMap(chunks) { chunk in
            var worker = Triangulator()
            return (tracks.count * chunk / chunks..<tracks.count * (chunk + 1) / chunks).map { worker.triangulate(tracks[$0], cameras, limit: limit) }
        }.flatMap { $0 }
    }

    /// Reuses its memory from one track to the next. There are so many that asking for it anew would take most of the time.
    private struct Triangulator {
        private var rays: [SIMD3<Float>] = [], origins: [SIMD3<Float>] = [], weights: [Double] = []
        private var some: [Int] = [], agree: [Int] = [], best: [Int] = [], pairs: [(Float, Int, Int)] = []

        mutating func triangulate(_ track: Track, _ cameras: [Camera?], limit: Float) -> (Track, SIMD3<Float>)? {
            let all = track.observations
            rays.removeAll(keepingCapacity: true); origins.removeAll(keepingCapacity: true)
            for o in all {
                let c = cameras[o.photo]!, d = SIMD3((o.position - c.center) / c.focal, 1)
                rays.append(simd_normalize(c.rotation.0 * d.x + c.rotation.1 * d.y + c.rotation.2 * d.z))
                origins.append(c.position)
            }
            /// Fills `agree` with the observations near where `p` projects.
            func check(_ p: SIMD3<Float>, _ agree: inout [Int]) {
                agree.removeAll(keepingCapacity: true)
                for (i, o) in all.enumerated() where error(cameras[o.photo]!, p, o.position) < limit { agree.append(i) }
            }

            best.removeAll(keepingCapacity: true); some.removeAll(keepingCapacity: true)
            some.append(contentsOf: all.indices)
            if let p = fit(some) { check(p, &best) }
            if best.count < all.count { // Something is off, so try pairs of rays, widest angles first
                pairs.removeAll(keepingCapacity: true)
                for i in all.indices { for j in all.indices where j > i { pairs.append((simd_dot(rays[i], rays[j]), i, j)) } }
                pairs.sort { $0.0 < $1.0 }
                for k in 0..<min(pairs.count, 20) {
                    let (_, i, j) = pairs[k * pairs.count / min(pairs.count, 20)]
                    some.removeAll(keepingCapacity: true); some.append(i); some.append(j)
                    if let p = fit(some) {
                        check(p, &agree)
                        if agree.count > best.count { swap(&agree, &best) }
                    }
                }
            }
            guard best.count >= 2, let point = fit(best) else { return nil }
            check(point, &agree)
            guard agree.count >= 2 else { return nil }
            let smallest = cos(smallestAngle)
            guard agree.contains(where: { i in agree.contains { simd_dot(simd_normalize(point - origins[i]), simd_normalize(point - origins[$0])) < smallest } }) else { return nil }
            return (agree.count == all.count ? track : Track(observations: agree.map { all[$0] }), point)
        }

        /// Closest point to the rays. Distant cameras count less.
        private mutating func fit(_ used: [Int]) -> SIMD3<Float>? {
            var x = SIMD3<Double>.zero
            weights.removeAll(keepingCapacity: true)
            for _ in used { weights.append(1) }
            for _ in 0..<2 {
                var m = simd_double3x3(0), v = SIMD3<Double>.zero
                for (w, i) in zip(weights, used) {
                    let d = SIMD3<Double>(rays[i]), o = SIMD3<Double>(origins[i])
                    let across = matrix_identity_double3x3 - simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
                    m += w * across
                    v += w * (across * o)
                }
                guard abs(m.determinant) > 1e-12 * pow(m[0][0] + m[1][1] + m[2][2], 3) else { return nil }
                x = m.inverse * v
                for (k, i) in used.enumerated() { weights[k] = 1 / max(simd_distance_squared(x, SIMD3<Double>(origins[i])), 1e-12) }
            }
            return SIMD3<Float>(x)
        }
    }
}
