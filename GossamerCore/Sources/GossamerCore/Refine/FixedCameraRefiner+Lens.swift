import Foundation
import GossamerTracking
import simd

extension FixedCameraRefiner
{
    struct Lens
    {
        var rotation: simd_double3x3
        var position: SIMD3<Double>
        var focal, center, bend: SIMD2<Double>

        /// The direction from which light came to a pixel, with z = 1.
        func ray(_ pixel: SIMD2<Double>) -> SIMD3<Double>
        {
            let bent = (pixel - center) / focal
            let target = simd_length(bent)
            guard target > 1e-12 else
            {
                return [0, 0, 1]
            }
            var r = target
            for _ in 0..<5
            {
                let r2 = r * r
                r -= (r * (1 + r2 * (bend.x + r2 * bend.y)) - target) / max(1 + r2 * (3 * bend.x + r2 * 5 * bend.y), 0.1)
            }
            return SIMD3(bent * (r / target), 1)
        }

        /// `ray` of many, eight at a time. Gives the same numbers.
        func rays(_ pixels: [SIMD2<Double>]) -> [SIMD3<Double>]
        {
            typealias Eight = SIMD8<Double>
            return [SIMD3<Double>](unsafeUninitializedCapacity: pixels.count) { result, count in
                count = pixels.count
                for from in stride(from: 0, to: pixels.count, by: 8)
                {
                    let some = from..<min(from + 8, pixels.count)
                    var x = Eight(repeating: 0)
                    var y = x
                    for i in some
                    {
                        x[i - from] = pixels[i].x
                        y[i - from] = pixels[i].y
                    }
                    x = (x - center.x) / focal.x
                    y = (y - center.y) / focal.y
                    let target: Eight = (x * x + y * y).squareRoot()
                    let k1 = Eight(repeating: bend.x)
                    let k2 = Eight(repeating: bend.y)
                    let one = Eight(repeating: 1)
                    var r = target
                    for _ in 0..<5
                    {
                        let r2: Eight = r * r
                        let bent: Eight = one + r2 * (k1 + r2 * k2)
                        let inner: Eight = 3 * k1 + r2 * 5 * k2
                        let slope: Eight = one + r2 * inner
                        let off: Eight = r * bent - target
                        r -= off / slope.replacing(with: 0.1, where: slope .< 0.1)
                    }
                    let scale = (r / target).replacing(with: 0, where: target .<= 1e-12)
                    x = x * scale
                    y = y * scale
                    for i in some
                    {
                        (result.baseAddress! + i).initialize(to: SIMD3(x[i - from], y[i - from], 1))
                    }
                }
            }
        }

        /// Takes a ray to the line in `other` where the same thing must be.
        func essential(to other: Lens) -> simd_double3x3
        {
            let r = other.rotation * rotation.transpose
            let t = other.rotation * (position - other.position)
            return simd_double3x3(columns: (simd_cross(t, r[0]), simd_cross(t, r[1]), simd_cross(t, r[2])))
        }

        /// Where two rays come closest.
        func meet(_ other: Lens, _ p: SIMD3<Double>, _ q: SIMD3<Double>) -> SIMD3<Double>
        {
            let u = simd_normalize(rotation.transpose * p)
            let v = simd_normalize(other.rotation.transpose * q)
            let w = other.position - position
            let uv = simd_dot(u, v)
            let d = max(1 - uv * uv, 1e-9)
            let s = (simd_dot(u, w) - uv * simd_dot(v, w)) / d
            let t = (uv * simd_dot(u, w) - simd_dot(v, w)) / d
            return (position + s * u + other.position + t * v) / 2
        }

        /// Whether two rays meet in front of both cameras, and not much farther away than the cameras are from each other.
        func isInFront(_ other: Lens, _ p: SIMD3<Double>, _ q: SIMD3<Double>) -> Bool
        {
            let u = rotation.transpose * p
            let v = other.rotation.transpose * q
            let w = other.position - position
            let uu = simd_dot(u, u)
            let uv = simd_dot(u, v)
            let vv = simd_dot(v, v)
            let uw = simd_dot(u, w)
            let vw = simd_dot(v, w)
            let d = uu * vv - uv * uv
            let s = (vv * uw - uv * vw) / d
            let t = (uv * uw - uu * vw) / d
            return s > 0.05 && t > 0.05 && s < 20 && t < 20
        }

        /// The same camera, with this lens
        func camera(like other: Camera) -> Camera
        {
            let r = rotation.transpose
            var camera = other
            camera.rotation = (SIMD3(r[0]), SIMD3(r[1]), SIMD3(r[2]))
            camera.translation = SIMD3(-(rotation * position))
            camera.focal = SIMD2(focal)
            return camera
        }
    }
}
