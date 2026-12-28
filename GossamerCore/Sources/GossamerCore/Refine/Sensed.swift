import Foundation
import simd

/// What a phone's own sensors say about a frame that Gossamer Capture filmed.
struct Sensed: Sendable {
    /// Frames with equal numbers are from the same movie, and measured their `turn` from the same directions.
    var movie: Int
    var seconds: Double
    /// From directions in which z is up to those of the upright picture. The gyroscope drifts, so frames close in time agree best.
    var turn: simd_float3x3?
    /// Where the phone found itself to be, if it did
    var pose: Pose?

    struct Pose: Sendable {
        /// The camera at the size of the photo
        var camera: Camera
        /// How far away most of what it sees is
        var distance: Float
        /// How many of its units make a meter, or 0 if LiDAR didn't tell
        var perMeter: Float
        /// Only cameras for which this is equal count from the same place: those of one stretch of one movie, or what `TakeAlignment` put together.
        var way: Int
    }

    /// Per photo, or nil if it isn't from such a movie. `poses` of several movies are put in one place, if they show the same.
    static func read(_ photos: [PhotoInfo], poses: Bool = false) -> [Sensed?] {
        var result = [Sensed?](repeating: nil, count: photos.count)
        let movies = Dictionary(grouping: photos.indices.filter { photos[$0].time != nil && photos[$0].cut == nil }) { photos[$0].url }
        for (number, (_, frames)) in movies.sorted(by: { $0.key.path < $1.key.path }).enumerated() {
            guard let file = photos[frames[0]].capture else { continue }
            // A take without motion still has pictures.
            let samples = (try? file.motion()) ?? [], known = poses ? (try? file.poses()) ?? [] : []
            for i in frames {
                let seconds = photos[i].time!.seconds
                result[i] = Sensed(movie: number, seconds: seconds, turn: attitude(samples, at: seconds).map { fromPhone(file.quarterTurns) * simd_float3x3($0.inverse) })
                result[i]!.pose = pose(photos[i], file, known, number)
            }
        }
        return poses ? TakeAlignment.joined(result, photos) : result
    }

    /// Where the camera of a frame was, between the two closest samples
    private static func pose(_ photo: PhotoInfo, _ file: CaptureFile, _ samples: [PoseSample], _ movie: Int) -> Pose? {
        let seconds = photo.time!.seconds, number = photo.track.flatMap { file.videos.firstIndex(of: $0) } ?? 0, lens = file.info.lenses[number]
        guard let after = samples.firstIndex(where: { $0.time >= seconds - 1e-4 }) ?? samples.indices.last, abs(samples[after].time - seconds) < 0.05, let focal = lens.focal else { return nil }
        let b = samples[after], a = after > 0 && samples[after - 1].stretch == b.stretch ? samples[after - 1] : b
        let share = b.time > a.time ? Float(min(max((seconds - a.time) / (b.time - a.time), 0), 1)) : 1
        var turn = simd_float3x3(simd_slerp(simd_quatf(vector: a.turn), simd_quatf(vector: b.turn), share)), place = a.place + share * (b.place - a.place)
        if number > 0, let m = lens.fromFirst, m.count == 12 {
            let own = simd_float3x3(rows: [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]])
            place -= (own * turn).transpose * SIMD3(m[3], m[7], m[11]) / 1000
            turn = own * turn
        }
        let quarter = simd_float3x3(rows: [[0, -1, 0], [1, 0, 0], [0, 0, 1]]), upright = (0..<file.quarterTurns).reduce(turn) { turned, _ in quarter * turned }, rows = upright.transpose
        let size = SIMD2(Float(photo.width), Float(photo.height)), zoom = max(size.x, size.y) / Float(max(lens.width, lens.height))
        return Pose(camera: Camera(rotation: (rows[0], rows[1], rows[2]), translation: -(upright * place), focal: (file.quarterTurns % 2 == 0 ? focal : [focal.y, focal.x]) * zoom,
                                   center: size / 2, width: photo.width, height: photo.height), distance: a.distance + share * (b.distance - a.distance),
                    perMeter: samples.last { $0.stretch == b.stretch }!.perMeter, way: movie * 1000 + Int(b.stretch))
    }

    /// From the phone's axes (x to the right, y up, z out of the screen) to those of a picture that its rear camera took and that was turned
    /// a quarter clockwise `quarterTurns` times to be upright. Once is how it is when the phone stands.
    static func fromPhone(_ quarterTurns: Int) -> simd_float3x3 {
        let quarter = simd_float3x3(rows: [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        return (0..<(quarterTurns + 3) % 4).reduce(simd_float3x3(diagonal: [1, -1, -1])) { turned, _ in quarter * turned }
    }

    /// How the phone was held, between the two closest samples. Nil if there are none within a twentieth of a second.
    static func attitude(_ samples: [MotionSample], at seconds: Double) -> simd_quatf? {
        var (low, high) = (0, samples.count)
        while low < high { let middle = (low + high) / 2; if samples[middle].time < seconds { low = middle + 1 } else { high = middle } }
        let near = [low - 1, low].filter(samples.indices.contains).filter { abs(samples[$0].time - seconds) < 0.05 }
        guard let first = near.first, let last = near.last else { return nil }
        let (a, b) = (samples[first], samples[last]), length = b.time - a.time
        return simd_slerp(simd_quatf(vector: a.attitude), simd_quatf(vector: b.attitude), length > 0 ? Float(min(max((seconds - a.time) / length, 0), 1)) : 0)
    }

}

/// Tells how photos are turned from how the phone was, once some have cameras.
struct TurnGuide: Sendable {
    /// More photos than these closest in time add drift, not certainty.
    private static let near = 7
    /// Per movie: when, and what takes the phone's directions to those of the cameras. If all are right, it is the same for all, but for drift.
    private var known: [Int: [(photo: Int, seconds: Double, frame: simd_float3x3)]] = [:]
    private let sensed: [Sensed?]

    init(_ sensed: [Sensed?], _ cameras: [Camera?]) {
        self.sensed = sensed
        for (i, camera) in cameras.enumerated() {
            guard let camera, let own = sensed[i], let turn = own.turn else { continue }
            known[own.movie, default: []].append((i, own.seconds, simd_float3x3(camera.matrix).transpose * turn))
        }
    }

    /// How `photo` is turned: what the photos close to it in time agree on, without itself. Nil if they don't, or are too few.
    func turn(of photo: Int) -> simd_float3x3? {
        guard let own = sensed[photo], let turn = own.turn else { return nil }
        let close = (known[own.movie] ?? []).filter { $0.photo != photo }.sorted { abs($0.seconds - own.seconds) < abs($1.seconds - own.seconds) }.prefix(Self.near).map(\.frame)
        guard close.count >= 3 else { return nil }
        // The one closest to all others
        let off = close.map { a in PoseComparison.median(close.map { Self.degrees(a, $0) }) }, best = off.indices.min { off[$0] < off[$1] }!
        return off[best] < 5 ? turn * close[best].transpose : nil
    }

    /// Starting cameras are guesses, each off by a few degrees or wrong altogether, while the phone knows its turns well. So this turns all cameras of a movie
    /// as the phone says, relative to what most of them agree on. They stay where they are. Leaves movies alone where too few agree.
    func corrected(_ cameras: [Camera?]) -> [Camera?] {
        var result = cameras
        for (_, all) in known where all.count >= 5 {
            let frames = all.map(\.frame), off = frames.map { a in PoseComparison.median(frames.map { Self.degrees(a, $0) }) }, best = off.indices.min { off[$0] < off[$1] }!
            let agree = frames.filter { Self.degrees(frames[best], $0) < 15 }
            guard agree.count * 2 > frames.count else { continue }
            // Their mean, made a rotation again
            let sum = agree.reduce(SIMD4<Float>.zero) { sum, frame in
                let turn = simd_quatf(frame * frames[best].transpose)
                return sum + (turn.real < 0 ? -turn.vector : turn.vector)
            }
            let mean = simd_float3x3(simd_quatf(vector: simd_normalize(sum))) * frames[best]
            for own in all {
                let turn = sensed[own.photo]!.turn! * mean.transpose, rows = turn.transpose, place = cameras[own.photo]!.position
                (result[own.photo]!.rotation, result[own.photo]!.translation) = ((rows[0], rows[1], rows[2]), -(turn * place))
            }
        }
        return result
    }

    /// Which way is down for all cameras together. Nil if no phone tells.
    var down: SIMD3<Float>? {
        let all = known.values.flatMap { $0 }.map { $0.frame * SIMD3<Float>(0, 0, -1) }, sum = all.reduce(.zero, +)
        return simd_length(sum) > 0.5 * Float(all.count) && !all.isEmpty ? simd_normalize(sum) : nil
    }

    /// By how many degrees `camera` is turned otherwise than the phone says. Nil if that can't be told.
    func error(of photo: Int, _ camera: Camera) -> Float? { turn(of: photo).map { Self.degrees($0, simd_float3x3(camera.matrix)) } }

    static func degrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float {
        let r = simd_quatf(a * b.transpose)
        return 2 * atan2(simd_length(r.imag), abs(r.real)) * 180 / .pi
    }
}

extension simd_float3x3 { init(_ m: simd_double3x3) { self.init(SIMD3<Float>(m[0]), SIMD3<Float>(m[1]), SIMD3<Float>(m[2])) } }
