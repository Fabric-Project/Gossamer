import Foundation
import simd

extension BundleAdjuster
{
    /// Fills `row`, which is large to copy. False if the camera can't see the point.
    func fill(_ row: inout ObservationRow, _ observation: Int, _ point: SIMD3<Double>, scale: Double) -> Bool
    {
        let photo = Int(photos[observation])
        let pose = state.poses[rigOf[photo]]
        let lensNumber = lensOf[photo]
        let lens = state.lenses[lensNumber]
        let inRig = pose.r * point + pose.t
        let position = turns[photo] * inRig
        guard let ray = direction(position, lensNumber), !Self.foldsBack(ray, lens) else
        {
            return false
        }
        let r2 = simd_length_squared(ray)
        let bend = 1 + r2 * (lens.z + r2 * lens.w)
        let focal = lens.lowHalf
        let error = focal * ray * bend + pose.center - pixels[observation]
        let weight = (1 / (1 + simd_length_squared(error) / (scale * scale))).squareRoot()
        let (dx, dy) = pixelDerivatives(position, ray, bend: bend, lensNumber, weight: weight)
        let toRig = turns[photo].transpose
        let (across, down) = (toRig * dx, toRig * dy)
        let toWorld = pose.r.transpose
        let bends = bends[lensNumber] ? weight * r2 : 0
        let free = isExact[lensNumber] ? 0 : weight
        row.turn = (simd_cross(inRig, across), simd_cross(inRig, down))
        row.shift = (across, down)
        row.point = (toWorld * across, toWorld * down)
        row.center = (SIMD3(free, 0, 0), SIMD3(0, free, 0))
        row.lens = (
            LensValues(ray.x * bend * free, 0, focal.x * ray.x * bends, focal.x * ray.x * bends * r2),
            LensValues(0, ray.y * bend * free, focal.y * ray.y * bends, focal.y * ray.y * bends * r2)
        )
        row.error = error * weight
        return true
    }

    /// How x and y in the photo follow the position of the point, as seen from the camera
    private func pixelDerivatives(_ position: SIMD3<Double>, _ ray: SIMD2<Double>, bend: Double, _ lensNumber: Int, weight: Double)
        -> ObservationRow.Pair
    {
        let lens = state.lenses[lensNumber]
        let focal = lens.lowHalf
        // How the bent ray follows the straight one
        let slope = 2 * (lens.z + 2 * lens.w * simd_length_squared(ray))
        let xx = focal.x * (bend + slope * ray.x * ray.x)
        let yy = focal.y * (bend + slope * ray.y * ray.y)
        let xy = slope * ray.x * ray.y
        if isFisheye[lensNumber]
        {
            let (rayX, rayY) = Self.angleDerivatives(position)
            return ((xx * rayX + focal.x * xy * rayY) * weight, (focal.y * xy * rayX + yy * rayY) * weight)
        }
        return (
            SIMD3(xx, focal.x * xy, -xx * ray.x - focal.x * xy * ray.y) * (weight / position.z),
            SIMD3(focal.y * xy, yy, -focal.y * xy * ray.x - yy * ray.y) * (weight / position.z)
        )
    }

    /// How the angles of a fisheye lens follow the position
    private static func angleDerivatives(_ position: SIMD3<Double>) -> ObservationRow.Pair
    {
        let across2 = position.x * position.x + position.y * position.y
        let distance2 = across2 + position.z * position.z
        let ratio = across2 > 1e-18 ? atan2(across2.squareRoot(), position.z) / across2.squareRoot() : 1 / position.z
        let isAside = across2 > 1e-8 * distance2
        let change = isAside ? (position.z / distance2 - ratio) / across2 : -2 / (3 * position.z * position.z * position.z)
        return (
            SIMD3(ratio + change * position.x * position.x, change * position.x * position.y, -position.x / distance2),
            SIMD3(change * position.x * position.y, ratio + change * position.y * position.y, -position.y / distance2)
        )
    }
}
