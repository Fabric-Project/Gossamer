import CoreMedia
import Foundation
import simd

/// What one of the cameras was set to from some time on.
public struct LensSample: Codable, Sendable, Equatable
{
    /// Seconds into the movie
    public var time: Double
    /// Number in `CaptureInfo.lenses`
    public var lens: Int
    /// In stored pixels
    public var focal, center: SIMD2<Float>?
    /// In seconds
    public var exposure: Double?
    public var iso: Double?

    public init(
        time: Double, lens: Int, focal: SIMD2<Float>? = nil, center: SIMD2<Float>? = nil, exposure: Double? = nil, iso: Double? = nil
    )
    {
        self.time = time
        self.lens = lens
        self.focal = focal
        self.center = center
        self.exposure = exposure
        self.iso = iso
    }

    /// Whether it differs by enough to be worth writing down
    public func differs(from other: LensSample) -> Bool
    {
        func moved(_ a: SIMD2<Float>?, _ b: SIMD2<Float>?) -> Bool
        {
            a.map { a in b.map { simd_distance(a, $0) > 0.05 } ?? true } ?? false
        }
        return moved(focal, other.focal) || moved(center, other.center) || exposure != other.exposure || iso != other.iso
    }
}
