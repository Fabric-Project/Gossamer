import Metal
import simd

/// The cameras and points known so far, to look at while they are being worked out, and later along with the splat.
public struct PreviewScene: Sendable
{
    public var shots: [Shot]
    public var points: [ColmapScene.Point]

    public init(shots: [Shot], points: [ColmapScene.Point])
    {
        self.shots = shots
        self.points = points
    }

    /// With the cameras that training uses.
    public init(_ found: Reconstruction)
    {
        self.init(
            shots: found.shots.map {
                Shot(photo: $0.photo, camera: $0.distortion == Distortion() ? $0.camera : $0.distortion.corrected($0.camera))
            }, points: found.points)
    }

    public func camera(of photo: Int) -> Camera?
    {
        shots.first { $0.photo == photo }?.camera
    }

    /// How long cameras are drawn: small enough that neighbors stay apart.
    var markerLength: Float
    {
        let places = shots.map(\.camera.position)
        guard places.count > 1 else
        {
            return 0.2
        }
        let gaps = places.indices.map { i in
            places.indices.reduce(Float.infinity) { $1 == i ? $0 : min($0, simd_distance(places[i], places[$1])) }
        }
        return min(max(PoseComparison.median(gaps) * 0.8, 0.05), 0.4)
    }

    /// The photo whose camera is drawn at `position`, in pixels of `view`.
    public func photo(at position: SIMD2<Float>, in view: Camera, within radius: Float) -> Int?
    {
        let length = markerLength
        return shots.compactMap { shot -> (photo: Int, distance: Float)? in
            let middle = shot.camera.position + shot.camera.rotation.2 * length / 2
            let p =
                SIMD3(simd_dot(view.rotation.0, middle), simd_dot(view.rotation.1, middle), simd_dot(view.rotation.2, middle))
                + view.translation
            guard p.z > 0.02, simd_distance(shot.camera.position, view.position) > length / 4 else
            {
                return nil
            }
            return (shot.photo, simd_distance(view.focal * SIMD2(p.x, p.y) / p.z + view.center, position))
        }.filter { $0.distance <= radius }.min { $0.distance < $1.distance }?.photo
    }
}
