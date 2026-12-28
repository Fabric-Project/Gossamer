import CoreGraphics
import CoreMedia
import GossamerTracking
import simd

extension PreviewScene
{
    /// Where Gossamer Capture says the frames of takes were taken, and what LiDAR saw from there, before anything is worked out. Nil for all else. Takes that
    /// can't be put in one place with the largest are left out. Reads from the movies, and follows takes that don't have the phone's way, so it may need seconds.
    public init?(recorded photos: [PhotoInfo])
    {
        guard photos.contains(where: { $0.capture != nil }) else
        {
            return nil
        }
        let sensed = Sensed.read(photos, poses: true)
        guard
            let way = Dictionary(grouping: photos.indices.filter { sensed[$0]?.pose != nil }, by: { sensed[$0]!.pose!.way }).max(by: {
                $0.value.count < $1.value.count
            }), way.value.count > 1
        else
        {
            return nil
        }
        let frames = way.value.sorted()
        // The phone counts z up, and what shows the scene counts y down.
        let level = simd_float3x3(rows: [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        let cameras = Dictionary(
            uniqueKeysWithValues: frames.map { i in
                var camera = sensed[i]!.pose!.camera
                camera.rotation = (level * camera.rotation.0, level * camera.rotation.1, level * camera.rotation.2) // Turns the world, not the camera
                return (i, camera)
            })
        var seen: [ColmapScene.Point] = []
        for (_, own) in Dictionary(
            grouping: frames.filter { photos[$0].hasDepth && sensed[$0]!.pose!.perMeter > 0 }, by: { photos[$0].url }
        ).sorted(by: { $0.key.path < $1.key.path })
        {
            let file = photos[own[0]].capture!
            let few = stride(from: 0, to: own.count, by: max((own.count + 11) / 12, 1)).map { own[$0] }
            let times = few.map { photos[$0].time! }
            guard let maps = try? file.depths(at: times),
                let pictures = try? Movie.frames(file.url, track: file.videos[0], times, longestSide: 320)
            else
            {
                continue
            }
            for ((photo, map), picture) in zip(zip(few, maps), pictures)
            {
                if let map
                {
                    seen += Self.cloud(map, picture, cameras[photo]!, perMeter: sensed[photo]!.pose!.perMeter)
                }
            }
        }
        // About as large as the result will be, so that the view stays steady
        let place = Similarity(
            scale: 5 / max(PoseComparison.median(frames.map { sensed[$0]!.pose!.distance }), 1e-6),
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
        self.init(
            shots: frames.map { Shot(photo: $0, camera: place.applied(to: cameras[$0]!)) },
            points: seen.map { .init(position: place.applied(to: $0.position), color: $0.color) })
    }

    /// The points of `recorded` moved to where these cameras are, along with the own ones. So what LiDAR saw stays in sight while cameras get better.
    public func adding(_ recorded: PreviewScene) -> PreviewScene
    {
        let own = Dictionary(shots.map { ($0.photo, $0.camera) }, uniquingKeysWith: { a, _ in a })
        let both = recorded.shots.compactMap { shot in own[shot.photo].map { (from: shot.camera, to: $0) } }
        guard both.count > 2, !recorded.points.isEmpty else
        {
            return self
        }
        guard let place = Similarity(moving: both) else
        {
            return self
        }
        return PreviewScene(
            shots: shots, points: points + recorded.points.map { .init(position: place.applied(to: $0.position), color: $0.color) })
    }

    /// What `map` measured, in the colors of the picture, without edges, where near and far mix. Only from where LiDAR is right.
    static func cloud(_ map: DepthPicture, _ picture: CGImage, _ camera: Camera, perMeter: Float, every step: Int = 3) -> [ColmapScene
        .Point]
    {
        let (w, h) = (map.width, map.height)
        let zoom = Float(w) / Float(camera.width)
        let nearest = nearestToTrust(map.meters)
        var colors = [UInt8](repeating: 0, count: w * h * 4)
        var found: [ColmapScene.Point] = []
        guard
            let context = CGContext(
                data: &colors, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else
        {
            return []
        }
        context.draw(picture, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let bytes = context.data?.assumingMemoryBound(to: UInt8.self) else
        {
            return []
        }
        for y in stride(from: 1, to: h - 1, by: step)
        {
            for x in stride(from: 1, to: w - 1, by: step)
            {
                let i = y * w + x
                let z = map.meters[i]
                guard z > nearest, z < 4, abs(map.meters[i + 1] - map.meters[i - 1]) < 0.05 * z,
                    abs(map.meters[i + w] - map.meters[i - w]) < 0.05 * z
                else
                {
                    continue
                }
                let ray = (SIMD2(Float(x) + 0.5, Float(y) + 0.5) - camera.center * zoom) / (camera.focal * zoom)
                let p = SIMD3(ray.x, ray.y, 1) * z * perMeter
                found.append(
                    .init(
                        position: camera.position + camera.rotation.0 * p.x + camera.rotation.1 * p.y + camera.rotation.2 * p.z,
                        color: [bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2]]))
            }
        }
        return found
    }
}
