import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

extension CGImagePropertyOrientation
{
    var swapsAxes: Bool { rawValue >= 5 }

    /// Takes an upright position to the stored one, given the stored size.
    func toStored(width w: Float, height h: Float) -> (x: SIMD2<Float>, y: SIMD2<Float>, offset: SIMD2<Float>)
    {
        switch self
        {
        case .up: ([1, 0], [0, 1], [0, 0])
        case .upMirrored: ([-1, 0], [0, 1], [w, 0])
        case .down: ([-1, 0], [0, -1], [w, h])
        case .downMirrored: ([1, 0], [0, -1], [0, h])
        case .leftMirrored: ([0, 1], [1, 0], [0, 0])
        case .right: ([0, -1], [1, 0], [0, h])
        case .rightMirrored: ([0, -1], [-1, 0], [w, h])
        case .left: ([0, 1], [-1, 0], [w, 0])
        }
    }
}
