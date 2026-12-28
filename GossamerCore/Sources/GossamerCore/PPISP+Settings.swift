import Foundation
import Metal
import simd

extension PPISP
{
    /// Matches `ISP` in PPISP.metal.
    struct Settings: Equatable
    {
        /// Exposure factor, 15 for vignetting, 8 for color and 12 for the tone curve
        var values: [Float]

        /// `photo` holds the exposure in stops, then offsets for blue, red, green and gray. `lens` holds 5 values of vignetting and then 4 of the
        /// curve for each channel.
        init(photo: ArraySlice<Double>, lens: ArraySlice<Double>, vignettes: Bool = true)
        {
            let p = Array(photo)
            let l = Array(lens)
            values = [Float(exp2(p[0]))] + (vignettes ? l[..<15].map { Float($0) } : [Float](repeating: 0, count: 15))
            values += PPISP.color(Array(p[1...])).map { Float($0) }
            for c in 0..<3
            {
                values += PPISP.curve(l, c).map { Float($0) }
            }
        }

        /// The same as `develop` in PPISP.metal without vignetting.
        func develop(_ color: SIMD3<Float>) -> SIMD3<Float>
        {
            var x = simd_max(color, .zero) * values[0]
            let k = Array(values[16..<24])
            let light = x.sum()
            let m = x.z * SIMD3(k[0], k[1], 1) + k[6] * x.x * SIMD3(k[2], k[3], 1) + k[7] * x.y * SIMD3(k[4], k[5], 1)
            let p = m * (light / (m.z + 1e-5))
            x = simd_clamp(SIMD3(p.x, p.y, p.z - p.x - p.y), .zero, .one)
            for c in 0..<3
            {
                let (toe, shoulder, gamma, center) = (values[24 + c * 4], values[25 + c * 4], values[26 + c * 4], values[27 + c * 4])
                let a = shoulder * center / (toe + (shoulder - toe) * center)
                let y = x[c] <= center ? a * pow(x[c] / center, toe) : 1 - (1 - a) * pow((1 - x[c]) / (1 - center), shoulder)
                x[c] = pow(max(y, 0), gamma)
            }
            return x
        }
    }
}
