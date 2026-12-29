import Foundation
import simd

/// Tells how photos are turned from how the phone was, once some have cameras.
struct TurnGuide: Sendable
{
    /// More photos than these closest in time add drift, not certainty.
    private static let near = 7
    /// Per movie: when, and what takes the phone's directions to those of the cameras. If all are right, it is the same for all, but for drift.
    private var known: [Int: [(photo: Int, seconds: Double, frame: simd_float3x3)]] = [:]
    private let sensed: [Sensed?]

    init(_ sensed: [Sensed?], _ cameras: [Camera?])
    {
        self.sensed = sensed
        for (i, camera) in cameras.enumerated()
        {
            guard let camera, let own = sensed[i], let turn = own.turn else
            {
                continue
            }
            known[own.movie, default: []].append((i, own.seconds, simd_float3x3(camera.matrix).transpose * turn))
        }
    }

    /// How `photo` is turned: what the photos close to it in time agree on, without itself. Nil if they don't, or are too few.
    func turn(of photo: Int) -> simd_float3x3?
    {
        guard let own = sensed[photo], let turn = own.turn else
        {
            return nil
        }
        let close = (known[own.movie] ?? []).filter { $0.photo != photo }.sorted {
            abs($0.seconds - own.seconds) < abs($1.seconds - own.seconds)
        }.prefix(Self.near).map(\.frame)
        guard close.count >= 3 else
        {
            return nil
        }
        // The one closest to all others
        let off = close.map { a in PoseComparison.median(close.map { Self.degrees(a, $0) }) }
        let best = off.indices.min { off[$0] < off[$1] }!
        return off[best] < 5 ? turn * close[best].transpose : nil
    }

    /// Starting cameras are guesses, each off by a few degrees or wrong altogether, while the phone knows its turns well. So this turns all cameras of a movie
    /// as the phone says, relative to what most of them agree on. They stay where they are. Leaves movies alone where too few agree.
    func corrected(_ cameras: [Camera?]) -> [Camera?]
    {
        var result = cameras
        for (_, all) in known where all.count >= 5
        {
            let frames = all.map(\.frame)
            let off = frames.map { a in PoseComparison.median(frames.map { Self.degrees(a, $0) }) }
            let best = off.indices.min { off[$0] < off[$1] }!
            let agree = frames.filter { Self.degrees(frames[best], $0) < 15 }
            guard agree.count * 2 > frames.count else
            {
                continue
            }
            // Their mean, made a rotation again
            let sum = agree.reduce(SIMD4<Float>.zero) { sum, frame in
                let turn = simd_quatf(frame * frames[best].transpose)
                return sum + (turn.real < 0 ? -turn.vector : turn.vector)
            }
            let mean = simd_float3x3(simd_quatf(vector: simd_normalize(sum))) * frames[best]
            for own in all
            {
                let turn = sensed[own.photo]!.turn! * mean.transpose
                let rows = turn.transpose
                let place = cameras[own.photo]!.position
                result[own.photo]!.rotation = (rows[0], rows[1], rows[2])
                result[own.photo]!.translation = -(turn * place)
            }
        }
        return result
    }

    /// Which way is down for all cameras together. Nil if no phone tells.
    var down: SIMD3<Float>?
    {
        let all = known.values.flatMap { $0 }.map { $0.frame * SIMD3<Float>(0, 0, -1) }
        let sum = all.reduce(.zero, +)
        return simd_length(sum) > 0.5 * Float(all.count) && !all.isEmpty ? simd_normalize(sum) : nil
    }

    /// By how many degrees `camera` is turned otherwise than the phone says. Nil if that can't be told.
    func error(of photo: Int, _ camera: Camera) -> Float?
    {
        turn(of: photo).map { Self.degrees($0, simd_float3x3(camera.matrix)) }
    }

    static func degrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float
    {
        let r = simd_quatf(a * b.transpose)
        return 2 * atan2(simd_length(r.imag), abs(r.real)) * 180 / .pi
    }
}
