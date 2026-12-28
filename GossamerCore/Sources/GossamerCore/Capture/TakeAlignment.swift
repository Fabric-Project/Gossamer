import CoreMedia
import Foundation
import GossamerTracking
import Metal
import Synchronization
import simd

/// Lines up the ways of several phones, or the stretches of one that lost its way. Each counts from where it began, but all know what is up, and LiDAR tells how
/// long a meter is and where the details in a picture are. So details that two ways both show leave only a turn to the side and a shift to find, and how much
/// they disagree about meters.
struct TakeAlignment
{
    /// Finds the move that most pairs of the same thing agree on, though most pairs may be wrong. `groups` are pairs from the same two pictures.
    static func fit(_ groups: [[(from: SIMD3<Float>, to: SIMD3<Float>)]], within limit: Float = 0.12) -> (
        move: Move, agree: Int, groups: Int
    )?
    {
        let groups = groups.filter { $0.count >= 8 }.sorted { $0.count > $1.count }.prefix(60)
        let all = groups.flatMap { $0 }
        guard !all.isEmpty else
        {
            return nil
        }
        var random = SeededRandom(state: 5)
        var best: (move: Move, agree: Int)?
        let some = Array(all.shuffled(using: &random).prefix(1500))
        func agree(_ move: Move, _ pairs: [(from: SIMD3<Float>, to: SIMD3<Float>)]) -> [(from: SIMD3<Float>, to: SIMD3<Float>)]
        {
            let place = move.similarity
            return pairs.filter { simd_distance(place.applied(to: $0.from), $0.to) < limit }
        }
        for k in 0..<4000
        {
            let group = groups[k % groups.count]
            let one = group.randomElement(using: &random)!
            let two = group.randomElement(using: &random)!
            guard simd_distance(one.from, two.from) > 0.3, let move = Move([one, two]), (0.7...1.4).contains(move.scale) else
            {
                continue
            }
            let count = agree(move, some).count
            if count > best?.agree ?? 0
            {
                best = (move, count)
            }
        }
        guard var move = best?.move else
        {
            return nil
        }
        for _ in 0..<8
        {
            if let better = Move(agree(move, all))
            {
                move = better
            }
        }
        let seen = groups.map { agree(move, $0).count }.filter { $0 >= 8 }
        return (move, seen.reduce(0, +), seen.count)
    }

    /// How many details must agree, and how many pairs of pictures must have some of them
    private static let enough = (details: 60, pairs: 3)

    /// Moves for all but the largest way, by `Sensed.Pose.way`, in meters: from it to the largest one. Those that can't be told are missing.
    static func moves(_ photos: [PhotoInfo], _ sensed: [Sensed?], device: MTLDevice) throws -> (main: Int, moves: [Int: Similarity])
    {
        let placed = photos.indices.filter { sensed[$0]?.pose != nil }
        let grouped: [Int: [Int]] = Dictionary(grouping: placed) { sensed[$0]!.pose!.way }
        let ways = grouped.sorted { a, b in a.value.count != b.value.count ? a.value.count > b.value.count : a.key < b.key }
        guard let main = ways.first?.key else
        {
            return (0, [:])
        }
        let chosen = choose(ways.map(\.value), photos, sensed)
        guard Set(chosen.map { sensed[$0]!.pose!.way }).count > 1 else
        {
            return (main, [:])
        }
        let seen = try compare(chosen, photos, sensed, device)
        let found = seen.compactMapValues { fit($0) }.filter { $0.value.agree >= enough.details && $0.value.groups >= enough.pairs }
        return (main, chain(found.mapValues { ($0.move.similarity, $0.agree) }, to: main))
    }

    /// Frames of each way that are compared: all against all, but not more than takes a few seconds
    private static func choose(_ ways: [[Int]], _ photos: [PhotoInfo], _ sensed: [Sensed?]) -> [Int]
    {
        let couples = Double(ways.count * max(ways.count - 1, 1))
        let most = min(16, max(Int((4000 / couples).squareRoot()), 4))
        return ways.flatMap { frames -> [Int] in
            let able = frames.filter { photos[$0].hasDepth && sensed[$0]!.pose!.perMeter > 0 }
            let count = min(most, able.count)
            return (0..<count).map { able[(2 * $0 + 1) * able.count / (2 * count)] }
        }
    }

    /// Where two ways see the same details, by both ways and per pair of pictures
    private static func compare(_ chosen: [Int], _ photos: [PhotoInfo], _ sensed: [Sensed?], _ device: MTLDevice) throws
        -> [SIMD2<Int>: [[(from: SIMD3<Float>, to: SIMD3<Float>)]]]
    {
        let gpu = try GPU(device: device)
        let (features, places) = try look(chosen, photos, sensed, gpu)
        let way = chosen.map { sensed[$0]!.pose!.way }
        let pairs = chosen.indices.flatMap { a in (a + 1..<chosen.count).filter { way[$0] != way[a] }.map { (a, $0) } }
        let matches = try FeatureMatcher(gpu: gpu, features: features).match(pairs)
        var seen: [SIMD2<Int>: [[(from: SIMD3<Float>, to: SIMD3<Float>)]]] = [:]
        for ((a, b), found) in zip(pairs, matches)
        {
            let both = found.compactMap { match in
                places[a][Int(match.a)].flatMap { from in places[b][Int(match.b)].map { (from: from, to: $0) } }
            }
            seen[[way[a], way[b]], default: []].append(both)
        }
        return seen
    }

    /// Details in some photos, and where they are in meters
    private static func look(_ chosen: [Int], _ photos: [PhotoInfo], _ sensed: [Sensed?], _ gpu: GPU) throws
        -> (features: [Features], places: [[SIMD3<Float>?]])
    {
        let maps = try depths(chosen, photos)
        let finder = try FeatureFinder(gpu: gpu)
        let set = PhotoSet(photos, processor: try ImageProcessor(gpu: gpu))
        var features: [Features] = []
        var places: [[SIMD3<Float>?]] = []
        try set.resized(chosen, longestSide: 1000) { batch in
            let found = try finder.find(batch.map(\.image), limit: 3000)
            features += found
            for ((i, image), own) in zip(batch, found)
            {
                let size = SIMD2(Float(image.width), Float(image.height))
                places.append(Self.places(own.positions.map { $0 / size }, sensed[i]!.pose!, maps[i]))
            }
        }
        return (features, places)
    }

    private static func depths(_ chosen: [Int], _ photos: [PhotoInfo]) throws -> [Int: DepthPicture]
    {
        var maps: [Int: DepthPicture] = [:]
        for (_, own) in Dictionary(grouping: chosen, by: { photos[$0].url })
        {
            for (i, map) in zip(own, try photos[own[0]].capture!.depths(at: own.map { photos[$0].time! }))
            {
                maps[i] = map
            }
        }
        return maps
    }

    /// `shares` say where details are in the picture, from 0 to 1.
    private static func places(_ shares: [SIMD2<Float>], _ pose: Sensed.Pose, _ map: DepthPicture?) -> [SIMD3<Float>?]
    {
        guard let map else
        {
            return shares.map { _ in nil }
        }
        let nearest = nearestToTrust(map.meters)
        let camera = pose.camera
        let back = simd_float3x3(camera.matrix).transpose
        return shares.map { share in
            map.meters(at: share, from: nearest).map { far in
                let ray = (share * SIMD2(Float(camera.width), Float(camera.height)) - camera.center) / camera.focal
                return camera.position / pose.perMeter + back * (SIMD3(ray, 1) * far)
            }
        }
    }

    /// The surest first, each onto one that is in place already
    private static func chain(_ found: [SIMD2<Int>: (move: Similarity, agree: Int)], to main: Int) -> [Int: Similarity]
    {
        var moves = [main: Similarity.identity]
        while let next = found.filter({ (moves[$0.key.x] == nil) != (moves[$0.key.y] == nil) }).max(by: { $0.value.agree < $1.value.agree })
        {
            if let known = moves[next.key.y]
            {
                moves[next.key.x] = known.after(next.value.move)
            }
            else
            {
                moves[next.key.y] = moves[next.key.x]!.after(next.value.move.inverse)
            }
        }
        moves[main] = nil
        return moves
    }

    /// The last ones, as the preview needs them, and then the solver
    private static let known = Mutex<(photos: [String], result: (main: Int, moves: [Int: Similarity]))?>(nil)

    /// The same with all poses in one place, as far as that can be found out.
    static func joined(_ sensed: [Sensed?], _ photos: [PhotoInfo]) -> [Sensed?]
    {
        guard Set(sensed.compactMap { $0?.pose?.way }).count > 1, let device = MTLCreateSystemDefaultDevice() else
        {
            return sensed
        }
        let ids = photos.map(\.id)
        let result: (main: Int, moves: [Int: Similarity])
        if let last = known.withLock({ $0 }), last.photos == ids
        {
            result = last.result
        }
        else
        {
            guard let new = try? moves(photos, sensed, device: device) else
            {
                return sensed
            }
            known.withLock { $0 = (ids, new) }
            result = new
        }
        let unit = sensed.lazy.compactMap { $0?.pose }.first { $0.way == result.main }?.perMeter ?? 0
        return sensed.map { own in
            guard var own, var pose = own.pose, let move = result.moves[pose.way], pose.perMeter > 0, unit > 0 else
            {
                return own
            }
            // From its units to meters, there, and to the units of the largest one
            let place = Similarity(scale: unit, rotation: .init(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero).after(move).after(
                Similarity(scale: 1 / pose.perMeter, rotation: .init(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero))
            pose.camera = place.applied(to: pose.camera)
            pose.distance = pose.distance * place.scale
            pose.perMeter = pose.perMeter * place.scale
            pose.way = result.main
            own.pose = pose
            return own
        }
    }
}
