import CoreGraphics
import CoreMedia
import CoreVideo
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
    /// Pixels from one row to the next
    let rowLength: Int
    /// Movies decode to blue, green, red. All else is red first.
    var isBlueFirst = false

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

    /// Upright pixels, sRGB without a `space`
    init(pixels: MTLBuffer, width: Int, height: Int, space: CGColorSpace? = nil)
    {
        self.pixels = pixels
        self.width = width
        self.height = height
        orientation = .up
        self.space = space
        rowLength = width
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
        rowLength = width
    }

    /// Whether a movie's frame can be used as it is.
    static func canRead(_ frame: CVPixelBuffer, _ info: PhotoInfo) -> Bool
    {
        CVPixelBufferGetWidth(frame) == info.width && CVPixelBufferGetHeight(frame) == info.height
            && CVPixelBufferGetPixelFormatType(frame) == kCVPixelFormatType_32BGRA
            && CVPixelBufferGetIOSurface(frame) != nil && CVImageBufferGetColorSpace(frame)?.takeUnretainedValue().model == .rgb
    }

    /// The very memory that the decoder wrote to, without a copy. `canRead` must be true.
    init(_ frame: CVPixelBuffer, device: MTLDevice) throws
    {
        width = CVPixelBufferGetWidth(frame)
        height = CVPixelBufferGetHeight(frame)
        orientation = .up
        space = CVImageBufferGetColorSpace(frame)?.takeUnretainedValue()
        let row = CVPixelBufferGetBytesPerRow(frame)
        let page = Int(getpagesize())
        let length = (row * height + page - 1) / page * page
        CVPixelBufferLockBaseAddress(frame, .readOnly)
        nonisolated(unsafe) let frame = frame
        let close: @Sendable () -> Void = { CVPixelBufferUnlockBaseAddress(frame, .readOnly) } // Also keeps it
        guard let base = CVPixelBufferGetBaseAddress(frame), Int(bitPattern: base) % page == 0, row % 4 == 0,
            row * height <= IOSurfaceGetAllocSize(CVPixelBufferGetIOSurface(frame)!.takeUnretainedValue()), // Which is mapped in whole pages
            let buffer = device.makeBuffer(bytesNoCopy: base, length: length, options: .storageModeShared, deallocator: { _, _ in close() })
        else
        {
            close()
            throw GossamerError.gpu("the GPU can't read the movie's frames")
        }
        pixels = buffer
        rowLength = row / 4
        isBlueFirst = true
    }

    /// Whether 8 bits per color can hold this space. Not extended ones, as in EXR files, and of linear light, the dark parts would be lost.
    private static func fitsBytes(_ space: CGColorSpace) -> Bool
    {
        space.model == .rgb && !CGColorSpaceUsesITUR_2100TF(space) && !CGColorSpaceUsesExtendedRange(space)
            && CGColorSpaceCreateLinearized(space) != space
    }
}
