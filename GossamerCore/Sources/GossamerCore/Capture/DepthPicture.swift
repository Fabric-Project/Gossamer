import AVFoundation
import CoreGraphics
import GossamerTracking
import Synchronization
import simd

/// Distances that LiDAR measured, upright.
public struct DepthPicture: Sendable
{
    public var time: CMTime
    public var width, height: Int
    /// In meters along the view, row by row. Infinite where unknown.
    public var meters: [Float]

    /// Turned a quarter clockwise, `count` times
    public func turned(_ count: Int) -> DepthPicture
    {
        guard count > 0 else
        {
            return self
        }
        var result = DepthPicture(time: time, width: height, height: width, meters: meters)
        for y in 0..<width
        {
            for x in 0..<height
            {
                result.meters[y * height + x] = meters[(height - 1 - x) * width + y]
            }
        }
        return result.turned(count - 1)
    }

    /// Near is red, and as far as LiDAR can be trusted is blue. Black where it is unknown or farther, or clear if that `isClear`. Each color step is the same
    /// share of the distance.
    public func image(isClear: Bool = false) -> CGImage?
    {
        let nearest: Float = 0.25
        let range = log(Lidar.farthest / nearest)
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for (i, z) in meters.enumerated()
        {
            let x = 1 - max(log(z / nearest), 0) / range
            // Google's Turbo colors, as the polynomials that Ruofei Du fitted to them
            let a = SIMD4<Float>(1, x, x * x, x * x * x)
            let b = SIMD2<Float>(a.w * x, a.w * x * x)
            let color =
                z < Lidar.farthest
                ? SIMD3(
                    simd_dot(a, [0.13572138, 4.61539260, -42.66032258, 132.13108234]) + simd_dot(b, [-152.94239396, 59.28637943]),
                    simd_dot(a, [0.09140261, 2.19418839, 4.84296658, -14.18503333]) + simd_dot(b, [4.27729857, 2.82956604]),
                    simd_dot(a, [0.10667330, 12.64194608, -60.58204836, 110.36276771]) + simd_dot(b, [-89.90310912, 27.34824973])) : .zero
            for k in 0..<3
            {
                bytes[i * 4 + k] = UInt8(min(max(color[k], 0), 1) * 255)
            }
            if isClear, !(z < Lidar.farthest)
            {
                bytes[i * 4 + 3] = 0
            }
        }
        guard let data = CGDataProvider(data: Data(bytes) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB) else
        {
            return nil
        }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4, space: space,
            bitmapInfo: CGBitmapInfo(rawValue: (isClear ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast).rawValue), provider: data,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
