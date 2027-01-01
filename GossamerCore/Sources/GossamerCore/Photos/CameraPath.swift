import Foundation
import simd

/// Where a camera was that moved while it filmed. Its lens stays the same all along.
public struct CameraPath: Sendable
{
    /// From first to last
    private(set) var places: [Place]

    init(_ places: [Place])
    {
        self.places = places.sorted { $0.seconds < $1.seconds }
    }

    /// Before the first place and after the last one, it stands still.
    func place(at seconds: Double) -> Place
    {
        guard let after = places.firstIndex(where: { $0.seconds >= seconds }) else
        {
            return places[places.count - 1]
        }
        guard after > 0 else
        {
            return places[0]
        }
        let (a, b) = (places[after - 1], places[after])
        return a.mixed(with: b, Float((seconds - a.seconds) / max(b.seconds - a.seconds, 1e-9)))
    }

    /// Where the camera was at each place of `track`, by which the phone says how it moved, in units and a world of its own. The phone knows short ways
    /// very well but gets lost on long ones, while each place here is a little off in a direction of its own. So all places nearby tell, by the way from
    /// there. `scale` is the length of the track's unit. Places farther away than `reach` seconds hardly count.
    func following(_ track: [Place], scale: Float, reach: Double) -> CameraPath
    {
        let own = CameraPath(track)
        let known = places.map { (place: $0, track: own.place(at: $0.seconds)) }
        return CameraPath(
            track.map { sample in
                let told = known.map { near -> (place: Place, weight: Float) in
                    let far = Float((near.place.seconds - sample.seconds) / reach)
                    return (Self.moved(near.place, as: near.track, to: sample, scale), exp(-far * far / 2))
                }
                return Self.mean(told, at: sample.seconds)
            })
    }

    /// Whether the camera stood still all along
    var isStanding: Bool { places.count == 1 }

    /// The same as if it had stood still, in the middle of all places
    func standing() -> CameraPath
    {
        places.isEmpty ? self : CameraPath([Self.mean(places.map { ($0, 1) }, at: places[0].seconds)])
    }

    private static func mean(_ places: [(place: Place, weight: Float)], at seconds: Double) -> Place
    {
        let first = places.max { $0.weight < $1.weight }!.place
        var (turn, position, gain, shift, sum) = (SIMD4<Float>.zero, SIMD3<Float>.zero, SIMD3<Float>.zero, SIMD2<Float>.zero, Float(0))
        for (place, weight) in places
        {
            turn += weight * (simd_dot(place.turn.vector, first.turn.vector) < 0 ? -place.turn.vector : place.turn.vector)
            position += weight * place.position
            gain += weight * place.gain
            shift += weight * place.shift
            sum += weight
        }
        return Place(seconds: seconds, turn: simd_quatf(vector: simd_normalize(turn)), position: position / sum, gain: gain / sum, shift: shift / sum)
    }

    /// Where a camera gets from `start` if it moves as another did from `from` to `to`
    private static func moved(_ start: Place, as from: Place, to: Place, _ scale: Float) -> Place
    {
        let step = from.turn.act(to.position - from.position) * scale
        return Place(
            seconds: to.seconds, turn: (to.turn * from.turn.inverse * start.turn).normalized,
            position: start.position + start.turn.inverse.act(step), gain: start.gain, shift: start.shift)
    }

    /// How long the unit of `track` is, going by how far both got between neighbors. 0 if they hardly moved, for then it doesn't matter.
    func scale(of track: [Place]) -> Float
    {
        let own = CameraPath(track)
        var (sum, weight) = (Float(0), Float(0))
        for (i, a) in places.enumerated()
        {
            for b in places[(i + 1)...].prefix(5)
            {
                let theirs = own.place(at: a.seconds).turn.act(own.place(at: b.seconds).position - own.place(at: a.seconds).position)
                sum += simd_dot(a.turn.act(b.position - a.position), theirs)
                weight += simd_length_squared(theirs)
            }
        }
        return weight > 1e-12 ? max(sum / weight, 0) : 0
    }

    func applied(_ similarity: Similarity) -> CameraPath
    {
        CameraPath(
            places.map {
                Place(
                    seconds: $0.seconds, turn: ($0.turn * similarity.rotation.inverse).normalized,
                    position: similarity.applied(to: $0.position), gain: $0.gain, shift: $0.shift)
            })
    }
}
