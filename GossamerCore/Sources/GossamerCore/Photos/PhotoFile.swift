import CoreGraphics
import CoreMedia
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

/// What a photo's header says. Frames of movies count as photos too.
public struct PhotoInfo: Sendable, Identifiable {
    /// Photos with equal settings were taken with the same lens, zoom and crop, so one description of the lens fits them all.
    struct Lens: Hashable, Sendable {
        var width, height: Int
        var model: String
        var focalLength, focalLength35: Double
    }

    /// The photo, or the movie it is a frame of.
    public let url: URL
    /// Where in the movie the frame is.
    public let time: CMTime?
    /// Which side of a panorama this is, if it is one.
    let side: Panorama.Side?
    /// Upright size in pixels.
    public let width, height: Int
    let lens: Lens
    /// How much light the settings let in, in stops: twice the time or sensitivity is 1 more. Nil if the file doesn't tell.
    let exposure: Double?
    let orientation: CGImagePropertyOrientation

    public init(_ url: URL) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = info[kCGImagePropertyPixelWidth] as? Int, let h = info[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0
        else { throw GossamerError.scene("\(url.lastPathComponent) can't be read") }
        (self.url, time, side) = (url, nil, nil)
        orientation = (info[kCGImagePropertyOrientation] as? UInt32).flatMap(CGImagePropertyOrientation.init) ?? .up
        (width, height) = orientation.swapsAxes ? (h, w) : (w, h)
        let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any], tiff = info[kCGImagePropertyTIFFDictionary] as? [CFString: Any]
        func number(_ key: CFString) -> Double { (exif?[key] as? NSNumber)?.doubleValue ?? 0 }
        let time = number(kCGImagePropertyExifExposureTime), stop = number(kCGImagePropertyExifFNumber), speed = ((exif?[kCGImagePropertyExifISOSpeedRatings] as? [NSNumber])?.first?.doubleValue ?? 0)
        exposure = time > 0 && stop > 0 && speed > 0 ? log2(time * speed / (stop * stop)) : nil
        lens = Lens(width: width, height: height, model: "\(tiff?[kCGImagePropertyTIFFModel] ?? "") \(exif?[kCGImagePropertyExifLensModel] ?? "")",
                    focalLength: number(kCGImagePropertyExifFocalLength), focalLength35: number(kCGImagePropertyExifFocalLenIn35mmFilm))
    }

    init(movie: URL, time: CMTime, width: Int, height: Int) {
        (url, self.time, side, self.width, self.height, orientation) = (movie, time, nil, width, height, .up)
        lens = Lens(width: width, height: height, model: movie.path, focalLength: 0, focalLength35: 0)
        exposure = nil
    }

    private init(_ side: Panorama.Side, of whole: PhotoInfo) {
        let edge = Panorama.edge(width: whole.width)
        (url, time, self.side, width, height, orientation, exposure) = (whole.url, whole.time, side, edge, edge, .up, whole.exposure)
        lens = Lens(width: edge, height: edge, model: whole.lens.model + " side", focalLength: 0, focalLength35: 0)
    }

    /// The six sides if this is a panorama, else just this.
    func sides(isPanorama: Bool) -> [PhotoInfo] { isPanorama ? Panorama.Side.allCases.map { PhotoInfo($0, of: self) } : [self] }

    /// What to decode for it. The sides of a panorama have it in common.
    var source: String { url.standardizedFileURL.path + (time.map { "@\($0.seconds)" } ?? "") }
    public var id: String { source + (side.map { "#\($0.name)" } ?? "") }

    /// The file's name, with the time for frames of a movie.
    public var name: String {
        let place = time.map { String(format: " at %d:%04.1f", Int($0.seconds) / 60, $0.seconds.truncatingRemainder(dividingBy: 60)) } ?? ""
        return url.lastPathComponent + place + (side.map { ", \($0.name)" } ?? "")
    }

    /// Numbers the lenses, from 0.
    static func lenses(_ infos: [PhotoInfo]) -> [Int] {
        var known: [Lens: Int] = [:]
        return infos.map { info in
            if let number = known[info.lens] { return number }
            known[info.lens] = known.count
            return known.count - 1
        }
    }

    /// A small upright copy to show. Blocks while it reads.
    public func thumbnail(longestSide: Int) -> CGImage? {
        guard let side else { return whole(longestSide: longestSide) }
        return whole(longestSide: longestSide * 3).flatMap { Panorama.show(side, of: $0, edge: longestSide) }
    }

    private func whole(longestSide: Int) -> CGImage? {
        if let time { return try? Movie.frames(url, [time], longestSide: longestSide)[0] }
        return CGImageSourceCreateWithURL(url as CFURL, nil).flatMap {
            CGImageSourceCreateThumbnailAtIndex($0, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                        kCGImageSourceThumbnailMaxPixelSize: longestSide] as CFDictionary)
        }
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

    /// Upright sRGB pixels
    init(pixels: MTLBuffer, width: Int, height: Int) { (self.pixels, self.width, self.height, orientation, space) = (pixels, width, height, .up, nil) }

    init(_ info: PhotoInfo, device: MTLDevice) throws {
        guard let source = CGImageSourceCreateWithURL(info.url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw GossamerError.scene("\(info.name) can't be read") }
        try self.init(image, info, device: device)
    }

    init(_ image: CGImage, _ info: PhotoInfo, device: MTLDevice) throws {
        (width, height, orientation) = (image.width, image.height, info.orientation)
        guard let buffer = device.makeBuffer(length: width * height * 4, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        // Drawing in the image's own color space copies the stored values. Others, such as gray or HDR, are converted here.
        let own = image.colorSpace.flatMap { Self.fitsBytes($0) ? $0 : nil }
        guard let context = CGContext(data: buffer.contents(), width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                      space: own ?? CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw GossamerError.scene("\(info.name) can't be read") }
        context.setBlendMode(.copy)
        context.interpolationQuality = .none
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        (pixels, space) = (buffer, own)
    }

    /// Whether 8 bits per color can hold this space. Not extended ones, as in EXR files, and of linear light, the dark parts would be lost.
    private static func fitsBytes(_ space: CGColorSpace) -> Bool {
        space.model == .rgb && !CGColorSpaceUsesITUR_2100TF(space) && !CGColorSpaceUsesExtendedRange(space) && CGColorSpaceCreateLinearized(space) != space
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
    /// Adds all photos and movies among `items`, and in the folders among them, to the `known` photos, in the order Finder
    /// sorts their names. Of a movie, the best frames are taken. In a folder with photos, movies are ignored, for Live Photos
    /// come with one each. Other files are ignored too; `unreadable` names files that are damaged. `progress` may throw to stop.
    public static func collect(_ items: [URL], adding known: [PhotoInfo] = [], progress: (Double) throws -> Void) rethrows -> (photos: [PhotoInfo], unreadable: [String]) {
        func isA(_ type: UTType) -> (URL) -> Bool { { UTType(filenameExtension: $0.pathExtension)?.conforms(to: type) ?? false } }
        var files: [URL] = [], movies: [URL] = []
        for item in items {
            if (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                let inside = FileManager.default.enumerator(at: item, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsPackageDescendants])?.allObjects as? [URL] ?? []
                let images = inside.filter(isA(.image))
                if images.isEmpty { movies += inside.filter(isA(.movie)) } else { files += images }
            } else if isA(.image)(item) { files.append(item) } else if isA(.movie)(item) { movies.append(item) }
        }
        var seen = Set(known.map(\.url.standardizedFileURL.path))
        files = files.filter { seen.insert($0.standardizedFileURL.path).inserted }
        movies = movies.filter { seen.insert($0.standardizedFileURL.path).inserted }
        let new = files, read = try! concurrentMap(new.count) { i -> [PhotoInfo]? in
            guard let photo = try? PhotoInfo(new[i]) else { return nil }
            return photo.sides(isPanorama: Panorama.isOne(width: photo.width, height: photo.height) { photo.whole(longestSide: 512) })
        }
        var photos = known + read.compactMap { $0 }.joined(), unreadable = zip(new, read).filter { $0.1 == nil }.map(\.0.lastPathComponent)
        for (i, movie) in movies.enumerated() {
            var stop: (any Error)?
            do {
                photos += try Movie.photos(movie) { share in
                    do { try progress((Double(i) + share) / Double(movies.count)) } catch { stop = error; throw error }
                }
            } catch { if stop == nil { unreadable.append(movie.lastPathComponent) } }
            if stop != nil { try progress(1) } // Throws again, as whoever stopped still wants to
        }
        photos.sort {
            let order = $0.url.path.localizedStandardCompare($1.url.path)
            guard order == .orderedSame else { return order == .orderedAscending }
            let (a, b) = ($0.time ?? .zero, $1.time ?? .zero)
            return a == b ? $0.side?.rawValue ?? 0 < $1.side?.rawValue ?? 0 : a < b
        }
        return (photos, unreadable)
    }

    public static func collect(_ items: [URL], adding known: [PhotoInfo] = []) -> (photos: [PhotoInfo], unreadable: [String]) {
        collect(items, adding: known) { _ in }
    }
}
