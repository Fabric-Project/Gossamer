import CoreMedia
import Foundation
import simd

extension CaptureInfo
{
    /// One of the phone's cameras. They are in the order of the movie's video tracks.
    public struct Lens: Codable, Sendable, Equatable
    {
        public var name: LensName
        /// Size of the pictures as stored, which may be on their side
        public var width, height: Int
        /// In stored pixels, when recording began. Nil if the phone didn't tell.
        public var focal, center: SIMD2<Float>?
        /// Where the first camera's points are for this one: 3 rows of a 3 x 4 matrix, with the shift in millimeters. Nil if the phone didn't tell.
        public var fromFirst: [Float]?
        /// How the lens bends the picture, if the phone told: around where, in stored pixels, and by which share of their distance from there the video
        /// has things farther out than they'd be without that. Evenly spaced, from the middle to the farthest corner. LiDAR's depth is bent the same.
        public var bendCenter: SIMD2<Float>?, bend: [Float]?

        public init(
            name: LensName, width: Int, height: Int, focal: SIMD2<Float>? = nil, center: SIMD2<Float>? = nil, fromFirst: [Float]? = nil
        )
        {
            self.name = name
            self.width = width
            self.height = height
            self.focal = focal
            self.center = center
            self.fromFirst = fromFirst
        }

        /// The focal length that would show as much on a full-frame camera, or 0
        var focal35: Double { focal.map { Double($0.x) / Double(simd_length(SIMD2(Float(width), Float(height)))) * 43.2666 } ?? 0 }
    }
}
