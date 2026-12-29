import simd

/// Finds the patch around a place in the next picture (Lucas-Kanade), first in small copies of both.
enum PatchFollower {
    /// Half the side of the patch
    private static let radius = 4
    private static let side = 2 * radius + 1
    private static let margin = Float(radius + 2)

    /// Starts to look at `guess`. Nil if it isn't clear.
    static func follow(_ from: SIMD2<Float>, _ guess: SIMD2<Float>, _ old: GrayPicture, _ new: GrayPicture) -> SIMD2<Float>? {
        withUnsafeTemporaryAllocation(of: SIMD3<Float>.self, capacity: side * side) { patch in
            var at = guess
            for level in stride(from: GrayPicture.levels - 1, through: 0, by: -1) {
                let scale = Float(1 << level)
                guard let slopes = read(patch, around: (from + 0.5) / scale - 0.5, old, level) else {
                    if level == 0 {
                        return nil
                    }
                    continue
                }
                guard let found = search(patch, slopes, from: (at + 0.5) / scale - 0.5, new, level), level > 0 || found.isClear else {
                    return nil
                }
                at = (found.place + 0.5) * scale - 0.5
            }
            return at
        }
    }

    private static func isInside(_ place: SIMD2<Float>, _ picture: GrayPicture, _ level: Int) -> Bool {
        let (width, height) = (Float(picture.width >> level), Float(picture.height >> level))
        return place.x >= margin && place.y >= margin && place.x < width - margin - 1 && place.y < height - margin - 1
    }

    /// Fills `patch` with brightness and its slopes. Nil at the edge and where nothing stands out.
    private static func read(
        _ patch: UnsafeMutableBufferPointer<SIMD3<Float>>, around place: SIMD2<Float>, _ picture: GrayPicture, _ level: Int
    ) -> PatchSlopes? {
        guard isInside(place, picture, level) else {
            return nil
        }
        var slopes = PatchSlopes()
        picture.pixels[level].withUnsafeBufferPointer { pixels in
            let sampler = SlopeSampler(pixels, picture.width >> level, place)
            for v in 0..<side {
                for u in 0..<side {
                    let sample = sampler.sample(u - radius, v - radius)
                    patch[v * side + u] = sample
                    slopes.add(sample)
                }
            }
        }
        slopes.mean /= Float(side * side)
        return slopes.determinant > 100 ? slopes : nil
    }

    private static func search(
        _ patch: UnsafeMutableBufferPointer<SIMD3<Float>>, _ slopes: PatchSlopes, from: SIMD2<Float>, _ picture: GrayPicture, _ level: Int
    ) -> (place: SIMD2<Float>, isClear: Bool)? {
        var place = from
        var off: Float = 0
        var step = SIMD2<Float>.zero
        for _ in 0..<(level == 0 ? 10 : 6) {
            guard isInside(place, picture, level) else {
                return nil
            }
            let (pull, sum) = picture.pixels[level].withUnsafeBufferPointer { pixels in
                compare(patch, slopes.mean, PatchSampler(pixels, picture.width >> level, place))
            }
            off = sum
            step = slopes.solve(pull)
            place -= step
            if simd_length_squared(step) < 1e-3 {
                break
            }
        }
        return (place, simd_length_squared(step) < 0.04 && off / Float(side * side) < 12)
    }

    /// Brightness as a whole may have changed.
    @inline(__always) private static func compare(
        _ patch: UnsafeMutableBufferPointer<SIMD3<Float>>, _ mean: Float, _ sampler: PatchSampler
    ) -> (pull: SIMD2<Float>, off: Float) {
        var other: Float = 0
        for v in 0..<side {
            for u in 0..<side {
                other += sampler.value(u - radius, v - radius)
            }
        }
        other /= Float(side * side)
        var pull = SIMD2<Float>.zero
        var off: Float = 0
        for v in 0..<side {
            for u in 0..<side {
                let old = patch[v * side + u]
                let error = sampler.value(u - radius, v - radius) - other - old.x + mean
                pull.x += error * old.y
                pull.y += error * old.z
                off += abs(error)
            }
        }
        return (pull, off)
    }
}
