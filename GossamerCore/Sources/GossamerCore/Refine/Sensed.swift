import Foundation
import simd

/// What a phone's own sensors say about a frame that Gossamer Capture filmed.
struct Sensed: Sendable
{
    /// Frames with equal numbers are from the same movie, and measured their `turn` from the same directions.
    var movie: Int
    var seconds: Double
    /// From directions in which z is up to those of the upright picture. The gyroscope drifts, so frames close in time agree best.
    var turn: simd_float3x3?
    /// Where the phone found itself to be, if it did
    var pose: Pose?

    /// Per photo, or nil if it isn't from such a movie. `poses` of several movies are put in one place, if they show the same.
    static func read(_ photos: [PhotoInfo], poses: Bool = false) -> [Sensed?]
    {
        var result = [Sensed?](repeating: nil, count: photos.count)
        let movies = Dictionary(grouping: photos.indices.filter { photos[$0].time != nil && photos[$0].cut == nil }) { photos[$0].url }
        for (number, (_, frames)) in movies.sorted(by: { $0.key.path < $1.key.path }).enumerated()
        {
            guard let file = photos[frames[0]].capture else
            {
                continue
            }
            // A take without motion still has pictures.
            let samples = (try? file.motion()) ?? []
            let known = poses ? (try? file.poses()) ?? [] : []
            for i in frames
            {
                let seconds = photos[i].time!.seconds
                result[i] = Sensed(
                    movie: number, seconds: seconds,
                    turn: attitude(samples, at: seconds).map { fromPhone(file.quarterTurns) * simd_float3x3($0.inverse) })
                result[i]!.pose = pose(photos[i], file, known, number)
            }
        }
        return poses ? TakeAlignment.joined(result, photos) : result
    }

    /// Where the camera of a frame was, between the two closest samples
    private static func pose(_ photo: PhotoInfo, _ file: CaptureFile, _ samples: [PoseSample], _ movie: Int) -> Pose?
    {
        let seconds = photo.time!.seconds
        let number = photo.track.flatMap { file.videos.firstIndex(of: $0) } ?? 0
        let lens = file.info.lenses[number]
        guard let after = samples.firstIndex(where: { $0.time >= seconds - 1e-4 }) ?? samples.indices.last,
            abs(samples[after].time - seconds) < 0.05, let focal = lens.focal
        else
        {
            return nil
        }
        let b = samples[after]
        let a = after > 0 && samples[after - 1].stretch == b.stretch ? samples[after - 1] : b
        let share = b.time > a.time ? Float(min(max((seconds - a.time) / (b.time - a.time), 0), 1)) : 1
        var turn = simd_float3x3(simd_slerp(simd_quatf(vector: a.turn), simd_quatf(vector: b.turn), share))
        var place = a.place + share * (b.place - a.place)
        if number > 0, let m = lens.fromFirst, m.count == 12
        {
            let own = simd_float3x3(rows: [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]])
            place -= (own * turn).transpose * SIMD3(m[3], m[7], m[11]) / 1000
            turn = own * turn
        }
        let quarter = simd_float3x3(rows: [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        let upright = (0..<file.quarterTurns).reduce(turn) { turned, _ in quarter * turned }
        let rows = upright.transpose
        let size = SIMD2(Float(photo.width), Float(photo.height))
        let zoom = max(size.x, size.y) / Float(max(lens.width, lens.height))
        return Pose(
            camera: Camera(
                rotation: (rows[0], rows[1], rows[2]), translation: -(upright * place),
                focal: (file.quarterTurns % 2 == 0 ? focal : [focal.y, focal.x]) * zoom,
                center: size / 2, width: photo.width, height: photo.height), distance: a.distance + share * (b.distance - a.distance),
            perMeter: samples.last { $0.stretch == b.stretch }!.perMeter, way: movie * 1000 + Int(b.stretch))
    }

    /// From the phone's axes (x to the right, y up, z out of the screen) to those of a picture that its rear camera took and that was turned
    /// a quarter clockwise `quarterTurns` times to be upright. Once is how it is when the phone stands.
    static func fromPhone(_ quarterTurns: Int) -> simd_float3x3
    {
        let quarter = simd_float3x3(rows: [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        return (0..<(quarterTurns + 3) % 4).reduce(simd_float3x3(diagonal: [1, -1, -1])) { turned, _ in quarter * turned }
    }

    /// How the phone was held, between the two closest samples. Nil if there are none within a twentieth of a second.
    static func attitude(_ samples: [MotionSample], at seconds: Double) -> simd_quatf?
    {
        var low = 0
        var high = samples.count
        while low < high
        {
            let middle = (low + high) / 2
            if samples[middle].time < seconds
            {
                low = middle + 1
            }
            else
            {
                high = middle
            }
        }
        let near = [low - 1, low].filter(samples.indices.contains).filter { abs(samples[$0].time - seconds) < 0.05 }
        guard let first = near.first, let last = near.last else
        {
            return nil
        }
        let (a, b) = (samples[first], samples[last])
        let length = b.time - a.time
        return simd_slerp(
            simd_quatf(vector: a.attitude), simd_quatf(vector: b.attitude),
            length > 0 ? Float(min(max((seconds - a.time) / length, 0), 1)) : 0)
    }

}
