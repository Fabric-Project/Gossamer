import CoreGraphics
import CoreMedia
import simd

extension PreviewScene {
    /// Where Gossamer Capture says the frames of a take were taken, and what LiDAR saw from there, before anything is worked out. Nil for all else. Reads from
    /// the movie, and follows takes that don't have the phone's way, so it may need seconds.
    public init?(recorded photos: [PhotoInfo]) {
        guard let first = photos.first(where: { $0.capture != nil }), let file = first.capture else { return nil }
        // Each take has a place of its own, and so has each stretch.
        let sensed = Sensed.read(photos.map { $0 }, poses: true)
        let own = photos.indices.filter { photos[$0].url == first.url && sensed[$0]?.pose != nil }
        guard let stretch = Dictionary(grouping: own, by: { sensed[$0]!.pose!.stretch }).max(by: { $0.value.count < $1.value.count }), stretch.value.count > 1 else { return nil }
        let frames = stretch.value.sorted { photos[$0].time! < photos[$1].time! }
        // The phone counts z up, and what shows the scene counts y down.
        let level = simd_float3x3(rows: [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        let cameras = Dictionary(uniqueKeysWithValues: frames.map { i in
            var camera = sensed[i]!.pose!.camera
            camera.rotation = (level * camera.rotation.0, level * camera.rotation.1, level * camera.rotation.2) // Turns the world, not the camera
            return (i, camera)
        })
        self.init(shots: frames.map { Shot(photo: $0, camera: cameras[$0]!) }, points: [])
        // About as large as the result will be, so that the view stays steady
        defer {
            let place = Similarity(scale: 5 / max(PoseComparison.median(frames.map { sensed[$0]!.pose!.distance }), 1e-6), rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
            for i in shots.indices { shots[i].camera = place.applied(to: shots[i].camera) }
            for i in points.indices { points[i].position = place.applied(to: points[i].position) }
        }
        let perMeter = ((try? file.poses()) ?? []).last { Int($0.stretch) == stretch.key }?.perMeter ?? 0, measured = frames.filter { photos[$0].hasDepth }
        guard perMeter > 0, !measured.isEmpty else { return }
        let few = stride(from: 0, to: measured.count, by: max((measured.count + 11) / 12, 1)).map { measured[$0] }, times = few.map { photos[$0].time! }
        guard let maps = try? file.depths(at: times), let pictures = try? Movie.frames(file.url, track: file.videos[0], times, longestSide: 320) else { return }
        for ((photo, map), picture) in zip(zip(few, maps), pictures) {
            if let map { points += Self.cloud(map, picture, cameras[photo]!, perMeter: perMeter) }
        }
    }

    /// The points of `recorded` moved to where these cameras are, along with the own ones. So what LiDAR saw stays in sight while cameras get better.
    public func adding(_ recorded: PreviewScene) -> PreviewScene {
        let own = Dictionary(shots.map { ($0.photo, $0.camera) }, uniquingKeysWith: { a, _ in a }), both = recorded.shots.compactMap { shot in own[shot.photo].map { (from: shot.camera, to: $0) } }
        guard both.count > 2, !recorded.points.isEmpty else { return self }
        guard let place = Similarity(moving: both) else { return self }
        return PreviewScene(shots: shots, points: points + recorded.points.map { .init(position: place.applied(to: $0.position), color: $0.color) })
    }

    /// What `map` measured, in the colors of the picture, without edges, where near and far mix. Only from where LiDAR is right.
    static func cloud(_ map: DepthPicture, _ picture: CGImage, _ camera: Camera, perMeter: Float, every step: Int = 3) -> [ColmapScene.Point] {
        let (w, h) = (map.width, map.height), zoom = Float(w) / Float(camera.width)
        var colors = [UInt8](repeating: 0, count: w * h * 4), found: [ColmapScene.Point] = []
        guard let context = CGContext(data: &colors, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return [] }
        context.draw(picture, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let bytes = context.data?.assumingMemoryBound(to: UInt8.self) else { return [] }
        for y in stride(from: 1, to: h - 1, by: step) {
            for x in stride(from: 1, to: w - 1, by: step) {
                let i = y * w + x, z = map.meters[i]
                guard z > 0.72, z < 4, abs(map.meters[i + 1] - map.meters[i - 1]) < 0.05 * z, abs(map.meters[i + w] - map.meters[i - w]) < 0.05 * z else { continue }
                let ray = (SIMD2(Float(x) + 0.5, Float(y) + 0.5) - camera.center * zoom) / (camera.focal * zoom), p = SIMD3(ray.x, ray.y, 1) * z * perMeter
                found.append(.init(position: camera.position + camera.rotation.0 * p.x + camera.rotation.1 * p.y + camera.rotation.2 * p.z, color: [bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2]]))
            }
        }
        return found
    }
}
