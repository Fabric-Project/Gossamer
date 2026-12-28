import CoreVideo
import CoreGraphics
import CoreMedia
import Foundation
import os
import ImageIO
import Metal
import UniformTypeIdentifiers

/// What a photo's header says. Frames of movies count as photos too.
public struct PhotoInfo: Sendable, Identifiable {
    /// Photos with equal settings were taken with the same lens, zoom and crop, so one description of the lens fits them all.
    struct Lens: Hashable, Sendable {
        var width, height: Int
        /// Camera and lens, if the file names them
        var model: String
        /// The movie, for those from one
        var movie = ""
        var track: CMPersistentTrackID?
        var focalLength, focalLength35: Double
        /// Whether flat pictures were cut from it. Width and height are always those of the whole photo.
        var isCut = false
    }

    /// The photo, or the movie it is a frame of.
    public let url: URL
    /// Where in the movie the frame is.
    public let time: CMTime?
    /// Which of the movie's videos it is from, or nil for the first. Gossamer Capture films with two cameras at once.
    public let track: CMPersistentTrackID?
    /// Which part of a panorama or fisheye photo this is, if it is one.
    let cut: Cut?
    /// Upright size in pixels.
    public let width, height: Int
    let lens: Lens
    /// How much light the settings let in, in stops: twice the time or sensitivity is 1 more. Nil if the file doesn't tell.
    let exposure: Double?
    let orientation: CGImagePropertyOrientation
    /// The movie it is from, if Gossamer Capture made that
    public let capture: CaptureFile?

    public init(_ url: URL) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = info[kCGImagePropertyPixelWidth] as? Int, let h = info[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0
        else { throw GossamerError.scene("\(url.lastPathComponent) can't be read") }
        (self.url, time, track, cut, capture) = (url, nil, nil, nil, nil)
        orientation = (info[kCGImagePropertyOrientation] as? UInt32).flatMap(CGImagePropertyOrientation.init) ?? .up
        (width, height) = orientation.swapsAxes ? (h, w) : (w, h)
        let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any], tiff = info[kCGImagePropertyTIFFDictionary] as? [CFString: Any]
        func number(_ key: CFString) -> Double { (exif?[key] as? NSNumber)?.doubleValue ?? 0 }
        let time = number(kCGImagePropertyExifExposureTime), stop = number(kCGImagePropertyExifFNumber), speed = ((exif?[kCGImagePropertyExifISOSpeedRatings] as? [NSNumber])?.first?.doubleValue ?? 0)
        exposure = time > 0 && stop > 0 && speed > 0 ? log2(time * speed / (stop * stop)) : nil
        lens = Lens(width: width, height: height, model: "\(tiff?[kCGImagePropertyTIFFModel] ?? "") \(exif?[kCGImagePropertyExifLensModel] ?? "")",
                    focalLength: number(kCGImagePropertyExifFocalLength), focalLength35: number(kCGImagePropertyExifFocalLenIn35mmFilm))
    }

    init(movie: URL, track: CMPersistentTrackID? = nil, time: CMTime, width: Int, height: Int, camera: String = "", focal35: Double = 0) {
        (url, self.track, self.time, cut, self.width, self.height, orientation) = (movie, track, time, nil, width, height, .up)
        capture = CaptureFile.known(movie)
        lens = Lens(width: width, height: height, model: camera, movie: movie.path, track: track, focalLength: 0, focalLength35: focal35)
        exposure = nil
    }

    /// The part `cut` of a photo, or all of it.
    init(_ cut: Cut?, of info: PhotoInfo) {
        (url, time, track, self.cut, orientation, exposure, capture) = (info.url, info.time, info.track, cut, info.orientation, info.exposure, info.capture)
        (width, height) = (cut?.width ?? info.lens.width, cut?.height ?? info.lens.height)
        var lens = info.lens
        lens.isCut = cut != nil
        self.lens = lens
    }

    /// What to decode for it. The parts of one photo have it in common.
    var source: String { url.standardizedFileURL.path + (track.map { "/\($0)" } ?? "") + (time.map { "@\($0.seconds)" } ?? "") }
    public var id: String { source + (cut.map { "#\($0.side.name)" } ?? "") }

    /// The file's name, with the time for frames of a movie.
    public var name: String {
        let place = time.map { String(format: " at %d:%04.1f", Int($0.seconds) / 60, $0.seconds.truncatingRemainder(dividingBy: 60)) } ?? ""
        return url.lastPathComponent + (track == nil ? "" : ", second camera") + place + (cut.map { ", \($0.side.name)" } ?? "")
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

    /// Whether LiDAR measured what it shows
    public var hasDepth: Bool { cut == nil && time != nil && capture?.depth != nil && (track == nil || track == capture?.videos[0]) }

    /// What LiDAR measured, in colors: see `DepthPicture.image`. Blocks while it reads.
    public func depthImage() -> CGImage? { hasDepth ? (try? capture!.depths(at: [time!]))?[0]?.image() : nil }

    /// A small upright copy to show. Blocks while it reads.
    public func thumbnail(longestSide: Int) -> CGImage? {
        guard let cut else { return whole(longestSide: longestSide) }
        return whole(longestSide: longestSide * 3).flatMap { cut.show($0, longestSide: longestSide) }
    }

    func whole(longestSide: Int) -> CGImage? {
        if let time { return try? Movie.frames(url, track: track, [time], longestSide: longestSide)[0] }
        return CGImageSourceCreateWithURL(url as CFURL, nil).flatMap {
            CGImageSourceCreateThumbnailAtIndex($0, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                        kCGImageSourceThumbnailMaxPixelSize: longestSide] as CFDictionary)
        }
    }
}

/// What took the photos. Without a choice, Gossamer finds out itself.
public enum LensKind: String, CaseIterable, Sendable {
    case automatic, normal, fisheye
    case panorama = "360"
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
    /// Pixels from one row to the next
    let rowLength: Int
    /// Movies decode to blue, green, red. All else is red first.
    var isBlueFirst = false

    init(_ info: PhotoInfo, device: MTLDevice) throws {
        guard let source = CGImageSourceCreateWithURL(info.url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw GossamerError.scene("\(info.name) can't be read") }
        try self.init(image, info, device: device)
    }

    /// Upright pixels, sRGB without a `space`
    init(pixels: MTLBuffer, width: Int, height: Int, space: CGColorSpace? = nil) {
        (self.pixels, self.width, self.height, orientation, self.space, rowLength) = (pixels, width, height, .up, space, width)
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
        (pixels, space, rowLength) = (buffer, own, width)
    }

    /// Whether a movie's frame can be used as it is.
    static func canRead(_ frame: CVPixelBuffer, _ info: PhotoInfo) -> Bool {
        CVPixelBufferGetWidth(frame) == info.width && CVPixelBufferGetHeight(frame) == info.height && CVPixelBufferGetPixelFormatType(frame) == kCVPixelFormatType_32BGRA
            && CVPixelBufferGetIOSurface(frame) != nil && CVImageBufferGetColorSpace(frame)?.takeUnretainedValue().model == .rgb
    }

    /// The very memory that the decoder wrote to, without a copy. `canRead` must be true.
    init(_ frame: CVPixelBuffer, device: MTLDevice) throws {
        (width, height, orientation, space) = (CVPixelBufferGetWidth(frame), CVPixelBufferGetHeight(frame), .up, CVImageBufferGetColorSpace(frame)?.takeUnretainedValue())
        let row = CVPixelBufferGetBytesPerRow(frame), page = Int(getpagesize()), length = (row * height + page - 1) / page * page
        CVPixelBufferLockBaseAddress(frame, .readOnly)
        nonisolated(unsafe) let frame = frame
        let close: @Sendable () -> Void = { CVPixelBufferUnlockBaseAddress(frame, .readOnly) } // Also keeps it
        guard let base = CVPixelBufferGetBaseAddress(frame), Int(bitPattern: base) % page == 0, row % 4 == 0, row * height <= IOSurfaceGetAllocSize(CVPixelBufferGetIOSurface(frame)!.takeUnretainedValue()), // Which is mapped in whole pages
              let buffer = device.makeBuffer(bytesNoCopy: base, length: length, options: .storageModeShared, deallocator: { _, _ in close() })
        else { close(); throw GossamerError.gpu("the GPU can't read the movie's frames") }
        (pixels, rowLength, isBlueFirst) = (buffer, row / 4, true)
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
    /// sorts their names. Of a movie, the best frames are taken,
    /// about `frames` if given. In a folder with photos, movies are ignored, for Live Photos
    /// come with one each. Other files are ignored too; `unreadable` names files that are damaged or show things in a way that
    /// Gossamer doesn't know. `progress` may throw to stop.
    public static func collect(_ items: [URL], adding known: [PhotoInfo] = [], lens: LensKind = .automatic, frames: Int? = nil, progress: (Double) throws -> Void) rethrows -> (photos: [PhotoInfo], unreadable: [String]) {
        var (files, movies) = files(in: items)
        var seen = Set(known.map(\.url.standardizedFileURL.path))
        files = files.filter { seen.insert($0.standardizedFileURL.path).inserted }
        movies = movies.filter { seen.insert($0.standardizedFileURL.path).inserted }
        let new = files, read = try! concurrentMap(new.count) { try? PhotoInfo(new[$0]) }, arranged = arrange(read.compactMap { $0 }, as: lens)
        var photos = known + arranged.photos, unreadable = zip(new, read).filter { $0.1 == nil }.map(\.0.lastPathComponent) + arranged.unknown
        for (i, movie) in movies.enumerated() {
            var stop: (any Error)?
            do {
                photos += try Movie.photos(movie, lens, count: frames) { share in
                    do { try progress((Double(i) + share) / Double(movies.count)) } catch { stop = error; throw error }
                }
            } catch {
                if stop == nil {
                    unreadable.append(movie.lastPathComponent)
                    Logger(subsystem: "graphics.fabric.gossamer", category: "photos").error("\(movie.lastPathComponent, privacy: .public): \("\(error)", privacy: .public)")
                    #if DEBUG
                    print("[photos] \(movie.lastPathComponent): \(error)")
                    #endif
                }
            }
            if stop != nil { try progress(1) } // Throws again, as whoever stopped still wants to
        }
        sort(&photos)
        return (photos, unreadable)
    }

    /// Groups `indices` by the photo or movie frame that they were cut from, in the order in which each first appears. Sides of one panorama or
    /// fisheye photo overlap, so keeping one of them out of training only means something without the others.
    public static func wholePhotos(_ photos: [PhotoInfo], among indices: [Int]) -> [[Int]] {
        var groups: [[Int]] = [], groupOfSource: [String: Int] = [:]
        for index in indices {
            let source = photos[index].source
            if let group = groupOfSource[source] {
                groups[group].append(index)
                continue
            }
            groupOfSource[source] = groups.count
            groups.append([index])
        }
        return groups
    }

    private static func sort(_ photos: inout [PhotoInfo]) {
        photos.sort {
            let order = $0.url.path.localizedStandardCompare($1.url.path)
            guard order == .orderedSame else { return order == .orderedAscending }
            let (a, b) = ($0.time ?? .zero, $1.time ?? .zero)
            return a == b ? $0.cut?.side.rawValue ?? 0 < $1.cut?.side.rawValue ?? 0 : a < b
        }
    }

    /// The photos and movies among files and in folders. Movies in folders only count if there are no photos.
    public static func files(in items: [URL]) -> (photos: [URL], movies: [URL]) {
        func isA(_ type: UTType) -> (URL) -> Bool { { UTType(filenameExtension: $0.pathExtension)?.conforms(to: type) ?? false } }
        var photos: [URL] = [], movies: [URL] = []
        for item in items {
            if (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                let inside = FileManager.default.enumerator(at: item, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsPackageDescendants])?.allObjects as? [URL] ?? []
                let images = inside.filter(isA(.image))
                if images.isEmpty { movies += inside.filter(isA(.movie)) } else { photos += images }
            } else if isA(.image)(item) { photos.append(item) } else if isA(.movie)(item) { movies.append(item) }
        }
        return (photos, movies)
    }

    public static func collect(_ items: [URL], adding known: [PhotoInfo] = [], lens: LensKind = .automatic, frames: Int? = nil) -> (photos: [PhotoInfo], unreadable: [String]) {
        collect(items, adding: known, lens: lens, frames: frames) { _ in }
    }

    /// The same photos, taken with another kind of lens than thought.
    public static func changed(_ photos: [PhotoInfo], to lens: LensKind) -> [PhotoInfo] {
        var seen = Set<String>(), result = arrange(photos.filter { seen.insert($0.source).inserted }.map { PhotoInfo(nil, of: $0) }, as: lens).photos
        sort(&result)
        return result
    }

    /// Cuts flat pictures from panoramas and fisheye photos among whole ones. What the files say decides, then how some photos of each lens
    /// look. `unknown` names files that need something else.
    static func arrange(_ photos: [PhotoInfo], as kind: LensKind) -> (photos: [PhotoInfo], unknown: [String]) {
        let urls = Array(Set(photos.map(\.url))), movies = Set(photos.filter { $0.time != nil }.map(\.url))
        var labels: [URL: Projection] = [:]
        if kind == .automatic {
            let read = try! concurrentMap(urls.count) { i -> Projection? in movies.contains(urls[i]) ? Projection.read(movie: urls[i]) : Projection.read(photo: urls[i]) }
            for (url, label) in zip(urls, read) { labels[url] = label }
        }
        var result: [PhotoInfo] = [], unknown = Set<String>()
        for (lens, all) in Dictionary(grouping: photos, by: \.lens) {
            let own = all.filter { labels[$0.url] != .unknown }, open = own.filter { labels[$0.url] == nil }
            unknown.formUnion(all.filter { labels[$0.url] == .unknown }.map(\.url.lastPathComponent))
            func looks<T: Sendable>(_ most: Int = 3, _ see: @Sendable (CGImage) -> T?) -> [T?] {
                let count = min(most, open.count), some = (0..<count).map { (k: Int) -> PhotoInfo in open[(2 * k + 1) * open.count / (2 * count)] }
                return try! concurrentMap(count) { i -> T? in some[i].whole(longestSide: 512).flatMap(see) }
            }
            let isWide = abs(lens.width - 2 * lens.height) <= 2
            var isPanorama = kind == .panorama && isWide, fisheye: Fisheye?
            if kind == .automatic, isWide, !open.isEmpty {
                let seen = looks { Panorama.isOne(width: lens.width, height: lens.height, small: $0) ? true : nil }
                isPanorama = seen.count { $0 != nil } * 2 > seen.count
            }
            let name = lens.model.lowercased(), says = ["fisheye", "fish-eye", "fish eye"].contains { (word: String) -> Bool in name.contains(word) }
            if kind == .fisheye || kind == .automatic && !isPanorama && !open.isEmpty {
                let circles = looks { Fisheye.Circle(in: $0) }.compactMap { $0 }.sorted { $0.radius < $1.radius }, isCircle = circles.count * 2 > min(3, open.count)
                let circle = isCircle ? circles[circles.count / 2] : nil, size = Float(lens.width)
                if kind == .fisheye || isCircle || says {
                    fisheye = Fisheye(width: lens.width, height: lens.height, circle: circle.map { .init(middle: $0.middle * size, radius: $0.radius * size) }, focal35: lens.focalLength35)
                }
            }
            let sides = Panorama.cuts(width: lens.width), flat = fisheye?.cuts() ?? []
            for photo in own {
                let label = labels[photo.url], cuts: [Cut] = label == .panorama || label == nil && isPanorama ? sides : label == nil ? flat : []
                result += cuts.isEmpty ? [photo] : cuts.map { PhotoInfo($0, of: photo) }
            }
        }
        return (result, unknown.sorted())
    }
}
