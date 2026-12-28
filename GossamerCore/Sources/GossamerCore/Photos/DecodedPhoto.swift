import CoreGraphics
import CoreMedia
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

/// Stored pixels in memory the GPU reads directly: not yet upright, and in the file's own colors.
struct DecodedPhoto: @unchecked Sendable
{ // Never written after decoding.
    let pixels: MTLBuffer
    let width, height: Int
    let orientation: CGImagePropertyOrientation
    /// Nil if the pixels are sRGB already.
    let space: CGColorSpace?

    /// Upright sRGB pixels
    init(pixels: MTLBuffer, width: Int, height: Int)
    {
        self.pixels = pixels
        self.width = width
        self.height = height
        orientation = .up
        space = nil
    }

    init(_ info: PhotoInfo, device: MTLDevice) throws
    {
        guard let source = CGImageSourceCreateWithURL(info.url as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
        else
        {
            throw GossamerError.scene("\(info.name) can't be read")
        }
        try self.init(image, info, device: device)
    }

    init(_ image: CGImage, _ info: PhotoInfo, device: MTLDevice) throws
    {
        width = image.width
        height = image.height
        orientation = info.orientation
        guard let buffer = device.makeBuffer(length: width * height * 4, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        // Drawing in the image's own color space copies the stored values. Others, such as gray or HDR, are converted here.
        let own = image.colorSpace.flatMap { Self.fitsBytes($0) ? $0 : nil }
        guard
            let context = CGContext(
                data: buffer.contents(), width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: own ?? CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else
        {
            throw GossamerError.scene("\(info.name) can't be read")
        }
        context.setBlendMode(.copy)
        context.interpolationQuality = .none
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        pixels = buffer
        space = own
    }

    /// Whether 8 bits per color can hold this space. Not extended ones, as in EXR files, and of linear light, the dark parts would be lost.
    private static func fitsBytes(_ space: CGColorSpace) -> Bool
    {
        space.model == .rgb && !CGColorSpaceUsesITUR_2100TF(space) && !CGColorSpaceUsesExtendedRange(space)
            && CGColorSpaceCreateLinearized(space) != space
    }
}
