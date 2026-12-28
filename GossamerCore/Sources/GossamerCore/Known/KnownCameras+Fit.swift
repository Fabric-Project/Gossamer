import Foundation
import simd

extension KnownCameras
{
    private static let fewest = 3
    /// How far the scene should be from the cameras
    static let usualDepth = 5.0
    /// Sizes may be rounded, but a photo that was cropped needs another lens.
    private static let largestStretch = 0.01

    /// Finds the camera of each photo by its name. Of `isMoving` ones, the movies of one moment, each must have one.
    public func fit(_ photos: [PhotoInfo], isMoving: Bool = false) throws -> CameraFit
    {
        guard photos.allSatisfy({ $0.cut == nil }) else
        {
            throw GossamerError.scene("saved cameras can't be used for 360° or fisheye pictures yet")
        }
        let paths = photos.map { isMoving ? $0.url.standardizedFileURL.path : $0.savedPath }
        let (places, isGuess) = NameMatcher.match(paths, to: shots.map(\.name))
        guard places.count >= Self.fewest, !isMoving || places.count == photos.count else
        {
            let none = "\(places.count == 0 ? "none" : "only \(places.count)") of the \(photos.count) \(isMoving ? "movies" : "photos")"
            throw GossamerError.scene("the names in \(folder.lastPathComponent) fit \(none)")
        }
        let placement = placement(for: places.values.sorted().map { shots[$0] })
        var largestError = 0.0
        var found: [Reconstruction.Shot] = []
        for (photo, place) in places.sorted(by: { $0.key < $1.key })
        {
            let (shot, error) = try self.shot(shots[place], photo, photos[photo], placement)
            found.append(shot)
            largestError = max(largestError, error)
        }
        let leftOut = photos.indices.filter { places[$0] == nil }.map { LeftOut(photo: $0, reason: .notInFile) }
        var reconstruction = Reconstruction(
            shots: found, points: movedPoints(placement), leftOut: leftOut, medianError: medianError(places.values),
            leastSupport: saved?.leastSupport ?? 0)
        reconstruction.origin = saved != nil && saved?.placement == nil ? nil : placement
        reconstruction.needsCheck = true
        return CameraFit(
            reconstruction: reconstruction, matched: places.count, total: photos.count, withoutPhoto: shots.count - places.count,
            isGuess: isGuess, lensError: largestError)
    }

    private func medianError(_ places: some Sequence<Int>) -> Float
    {
        if let saved
        {
            return saved.medianError
        }
        let errors = places.compactMap { shots[$0].error }.sorted()
        return errors.isEmpty ? 0 : Float(errors[errors.count / 2])
    }

    /// One camera at the size of its photo
    private func shot(_ shot: Shot, _ photo: Int, _ info: PhotoInfo, _ placement: Placement) throws -> (Reconstruction.Shot, Double)
    {
        let scale = SIMD2(Double(info.width) / Double(shot.lens.width), Double(info.height) / Double(shot.lens.height))
        guard abs(scale.x / scale.y - 1) < Self.largestStretch else
        {
            let sizes = "\(shot.lens.width) × \(shot.lens.height) pixels, but \(info.name) has \(info.width) × \(info.height)"
            throw GossamerError.scene("the camera is for \(sizes). Was the photo cropped or turned?")
        }
        let lens = shot.lens.simplified()
        guard lens.error * scale.x <= KnownLens.largestError else
        {
            let error = String(format: "%.1f", lens.error * scale.x)
            throw GossamerError.scene(
                "the lens of \(info.name) bends the picture in a way that Gossamer doesn't know (\(error) pixels). Undistort the photos first")
        }
        let (rotation, translation) = placement.applied(rotation: shot.rotation, translation: shot.translation)
        let rows = rotation.transpose
        let camera = Camera(
            rotation: (SIMD3<Float>(rows[0]), SIMD3<Float>(rows[1]), SIMD3<Float>(rows[2])), translation: SIMD3<Float>(translation),
            focal: SIMD2<Float>(lens.focal * scale), center: SIMD2<Float>(lens.center * scale), width: info.width, height: info.height)
        var result = Reconstruction.Shot(photo: photo, camera: camera, distortion: lens.distortion, support: shot.seen)
        if let picture = saved?.pictures.first(where: { $0.name == shot.name }), picture.gain.count == 3
        {
            result.gain = SIMD3(picture.gain)
            result.support = picture.support
        }
        return (result, lens.error * scale.x)
    }

    // MARK: Space

    /// Upright, around the middle of the scene, and as large as Gossamer needs it: what is nearer than 0.2 isn't drawn.
    private func placement(for used: [Shot]) -> Placement
    {
        if let saved
        {
            return saved.placement ?? Placement()
        }
        let down = used.reduce(SIMD3<Double>.zero) { $0 + $1.rotation.transpose[1] } / Double(used.count)
        // Photos taken in all directions have no common up.
        let turn = simd_length(down) > 0.3 ? simd_quatd(from: simd_normalize(down), to: [0, 1, 0]) : simd_quatd(real: 1, imag: .zero)
        let places = points.isEmpty ? used.map(\.position) : points.map(\.position)
        let middle = SIMD3((0..<3).map { axis in places.map { $0[axis] }.sorted()[places.count / 2] })
        let scale = Self.usualDepth / max(points.isEmpty ? spread(used, middle) : medianDepth(used), 1e-12)
        return Placement(scale: scale, turn: turn, shift: -scale * turn.act(middle))
    }

    /// Without points there is no telling how far away the scene is, but cameras often stand around it.
    private func spread(_ used: [Shot], _ middle: SIMD3<Double>) -> Double
    {
        used.map { simd_distance($0.position, middle) }.max() ?? 1
    }

    private func medianDepth(_ used: [Shot]) -> Double
    {
        let someShots = stride(from: 0, to: used.count, by: used.count / 40 + 1).map { used[$0] }
        let somePoints = stride(from: 0, to: points.count, by: points.count / 2000 + 1).map { points[$0].position }
        let depths = someShots.flatMap { shot in
            somePoints.compactMap { point -> Double? in
                let place = shot.rotation * point + shot.translation
                guard place.z > 0 else
                {
                    return nil
                }
                let pixel = shot.lens.project(SIMD2(place.x, place.y) / place.z)
                let isSeen = pixel.x >= 0 && pixel.y >= 0 && pixel.x < Double(shot.lens.width) && pixel.y < Double(shot.lens.height)
                return isSeen ? place.z : nil
            }
        }.sorted()
        return depths.isEmpty ? spread(used, .zero) : depths[depths.count / 2]
    }

    /// Without those that are absurdly far away, which would stretch the whole scene
    private func movedPoints(_ placement: Placement) -> [ColmapScene.Point]
    {
        let farthest = 100 * Self.usualDepth
        return points.map { ColmapScene.Point(position: SIMD3<Float>(placement.applied(to: $0.position)), color: $0.color) }
            .filter { Double(simd_length($0.position)) < farthest }
    }
}
