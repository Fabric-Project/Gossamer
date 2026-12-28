import Foundation
import simd

extension BundleAdjuster
{
    /// What the solver makes as small as it can. `scale` is the error in pixels beyond which an observation starts to lose influence.
    func cost(_ state: State, _ scale: Double) -> Double
    {
        let fits: [Double] = parallel { (range: Range<Int>) -> Double in
            var sum = 0.0
            for point in range
            {
                for observation in starts[point]..<starts[point + 1]
                {
                    sum += log1p(squaredError(observation, state.points[point], state) / (scale * scale))
                }
            }
            return sum
        }
        let shift = zip(state.poses, rigLens).reduce(0.0) { sum, pose in
            sum + simd_length_squared(pose.0.center - usualCenters[pose.1])
        }
        let bend = state.lenses.reduce(0.0) { $0 + ($1.z * $1.z + $1.w * $1.w) / (Self.usualBend * Self.usualBend) }
        return fits.reduce(0, +) + shift / (usualShift * usualShift) + bend
    }

    /// A point behind a camera, or so far to the side that the distortion folds back, counts as very wrong.
    private func squaredError(_ observation: Int, _ point: SIMD3<Double>, _ state: State) -> Double
    {
        let photo = Int(photos[observation])
        let pose = state.poses[rigOf[photo]]
        let lens = state.lenses[lensOf[photo]]
        guard let ray = direction(turns[photo] * (pose.r * point + pose.t), lensOf[photo]), !Self.foldsBack(ray, lens) else
        {
            return 1e12
        }
        let r2 = simd_length_squared(ray)
        return simd_length_squared(lens.lowHalf * ray * (1 + r2 * (lens.z + r2 * lens.w)) + pose.center - pixels[observation])
    }

    /// Where `position`, as seen from a camera, is on a picture with focal length 1 and no distortion. Nil if it is behind the camera.
    func direction(_ position: SIMD3<Double>, _ lens: Int) -> SIMD2<Double>?
    {
        if isFisheye[lens]
        {
            return Self.angles(position)
        }
        return position.z > 1e-6 ? SIMD2(position.x, position.y) / position.z : nil
    }

    static func foldsBack(_ ray: SIMD2<Double>, _ lens: LensValues) -> Bool
    {
        let r2 = simd_length_squared(ray)
        return !(1 + r2 * (3 * lens.z + 5 * lens.w * r2) > 0.1)
    }

    /// Which way `position` is from a camera's axis, as far as the angle to it. Nil if it is too far behind.
    private static func angles(_ position: SIMD3<Double>) -> SIMD2<Double>?
    {
        let across = SIMD2(position.x, position.y)
        let distance = simd_length(across)
        let angle = atan2(distance, position.z)
        return angle < 2.6 ? across * (distance > 1e-9 ? angle / distance : 1 / position.z) : nil
    }
}
