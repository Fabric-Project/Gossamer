import CoreGraphics
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

/// What a photo's header says.
public struct PhotoInfo: Sendable {
    /// Photos with equal settings were taken with the same lens, zoom and crop, so one description of the lens fits them all.
    struct Lens: Hashable, Sendable {
        var width, height: Int
        var model: String
        var focalLength, focalLength35: Double
    }

    public let url: URL
    /// Upright size in pixels.
    public let width, height: Int
    let lens: Lens
    let orientation: CGImagePropertyOrientation

    public init(_ url: URL) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = info[kCGImagePropertyPixelWidth] as? Int, let h = info[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0
        else { throw KataError.scene("\(url.lastPathComponent) can't be read") }
        self.url = url
        orientation = (info[kCGImagePropertyOrientation] as? UInt32).flatMap(CGImagePropertyOrientation.init) ?? .up
        (width, height) = orientation.swapsAxes ? (h, w) : (w, h)
        let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any], tiff = info[kCGImagePropertyTIFFDictionary] as? [CFString: Any]
        func number(_ key: CFString) -> Double { (exif?[key] as? NSNumber)?.doubleValue ?? 0 }
        lens = Lens(width: width, height: height, model: "\(tiff?[kCGImagePropertyTIFFModel] ?? "") \(exif?[kCGImagePropertyExifLensModel] ?? "")",
                    focalLength: number(kCGImagePropertyExifFocalLength), focalLength35: number(kCGImagePropertyExifFocalLenIn35mmFilm))
    }
}

extension CGImagePropertyOrientation {
    var swapsAxes: Bool { rawValue >= 5 }

    /// Takes an upright position to the stored one, given the stored size.
    func toStored(width w: Float, height h: Float) -> (x: SIMD2<Float>, y: SIMD2<Float>, offset: SIMD2<Float>) {
        switch self {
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

/// Stored pixels in memory the GPU reads directly: not yet upright, and in the file's own colors.
struct DecodedPhoto: @unchecked Sendable { // Never written after decoding.
    let pixels: MTLBuffer
    let width, height: Int
    let orientation: CGImagePropertyOrientation
    /// Nil if the pixels are sRGB already.
    let space: CGColorSpace?

    init(_ info: PhotoInfo, device: MTLDevice) throws {
        let failure = KataError.scene("\(info.url.lastPathComponent) can't be read")
        guard let source = CGImageSourceCreateWithURL(info.url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary) else { throw failure }
        (width, height, orientation) = (image.width, image.height, info.orientation)
        guard let buffer = device.makeBuffer(length: width * height * 4, options: .storageModeShared) else {
            throw KataError.gpu("not enough memory for the photos")
        }
        // Drawing in the image's own color space copies the stored values. Others, such as gray or HDR, are converted here.
        let own = image.colorSpace.flatMap { $0.model == .rgb && !CGColorSpaceUsesITUR_2100TF($0) ? $0 : nil }
        guard let context = CGContext(data: buffer.contents(), width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                      space: own ?? CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw failure }
        context.setBlendMode(.copy)
        context.interpolationQuality = .none
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        (pixels, space) = (buffer, own)
    }
}

/// A color space as a table of what its colors are in sRGB, which works for any profile.
enum ColorTable {
    static let size = 65

    /// `size`³ RGBA colors, red fastest. Values outside 0...1 lie outside sRGB. Nil if the space matches sRGB.
    static func make(from space: CGColorSpace) -> [SIMD4<Float>]? {
        let n = size, count = n * n * n, step = 1 / Float(n - 1)
        var colors = (0..<count).map { SIMD4(Float($0 % n) * step, Float($0 / n % n) * step, Float($0 / n / n) * step, 1) }
        let original = colors
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        let data = colors.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(width: n * n, height: n, bitsPerComponent: 32, bitsPerPixel: 128, bytesPerRow: n * n * 16, space: space,
                                  bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: false, intent: .relativeColorimetric)
        else { return nil }
        colors.withUnsafeMutableBytes { bytes in
            let context = CGContext(data: bytes.baseAddress, width: n * n, height: n, bitsPerComponent: 32, bytesPerRow: n * n * 16,
                                    space: CGColorSpace(name: CGColorSpace.extendedSRGB)!, bitmapInfo: info.rawValue)
            context?.setBlendMode(.copy)
            context?.interpolationQuality = .none
            context?.draw(image, in: CGRect(x: 0, y: 0, width: n * n, height: n))
        }
        let change = zip(colors, original).map { let d = $0 - $1; return max(abs(d.x), abs(d.y), abs(d.z)) }.max()!
        return change < 1 / 255 ? nil : colors
    }
}

extension PhotoInfo {
    /// All photos among `items` and in the folders among them, in the order Finder sorts their names. Other files are ignored;
    /// `unreadable` names photos that are damaged.
    public static func collect(_ items: [URL]) -> (photos: [PhotoInfo], unreadable: [String]) {
        func isImage(_ url: URL) -> Bool { UTType(filenameExtension: url.pathExtension)?.conforms(to: .image) ?? false }
        var files: [URL] = []
        for item in items {
            if (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                let inside = FileManager.default.enumerator(at: item, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsPackageDescendants])
                files += (inside?.allObjects as? [URL] ?? []).filter(isImage)
            } else if isImage(item) { files.append(item) }
        }
        var seen = Set<String>()
        files = files.filter { seen.insert($0.standardizedFileURL.path).inserted }.sorted { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
        let sorted = files, read = try! concurrentMap(sorted.count) { try? PhotoInfo(sorted[$0]) }
        return (read.compactMap { $0 }, zip(sorted, read).filter { $0.1 == nil }.map(\.0.lastPathComponent))
    }
}
