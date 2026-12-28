import CoreGraphics
import Metal
import simd

/// Upright sRGB pixels in GPU memory: 8-bit RGBA, row by row. Alpha is 0 where the photo shows nothing, as around the circle of a fisheye lens.
public struct PixelImage: @unchecked Sendable
{ // Never written after processing.
    let pixels: MTLBuffer
    public let width, height: Int

    /// A copy on the CPU.
    public var photo: Photo { Photo(width: width, height: height, rgba: pixels.array(of: UInt8.self, count: width * height * 4)) }
}
