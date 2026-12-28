import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

/// What a photo's header says. Frames of movies count as photos too.
public struct PhotoInfo: Sendable, Identifiable
{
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

    public init(_ url: URL) throws
    {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let w = info[kCGImagePropertyPixelWidth] as? Int, let h = info[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0
        else
        {
            throw GossamerError.scene("\(url.lastPathComponent) can't be read")
        }
        self.url = url
        time = nil
        track = nil
        cut = nil
        capture = nil
        orientation = (info[kCGImagePropertyOrientation] as? UInt32).flatMap(CGImagePropertyOrientation.init) ?? .up
        (width, height) = orientation.swapsAxes ? (h, w) : (w, h)
        let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any]
        let tiff = info[kCGImagePropertyTIFFDictionary] as? [CFString: Any]
        func number(_ key: CFString) -> Double
        {
            (exif?[key] as? NSNumber)?.doubleValue ?? 0
        }
        let time = number(kCGImagePropertyExifExposureTime)
        let stop = number(kCGImagePropertyExifFNumber)
        let speed = ((exif?[kCGImagePropertyExifISOSpeedRatings] as? [NSNumber])?.first?.doubleValue ?? 0)
        exposure = time > 0 && stop > 0 && speed > 0 ? log2(time * speed / (stop * stop)) : nil
        lens = Lens(
            width: width, height: height, model: "\(tiff?[kCGImagePropertyTIFFModel] ?? "") \(exif?[kCGImagePropertyExifLensModel] ?? "")",
            focalLength: number(kCGImagePropertyExifFocalLength), focalLength35: number(kCGImagePropertyExifFocalLenIn35mmFilm))
    }

    init(movie: URL, track: CMPersistentTrackID? = nil, time: CMTime, width: Int, height: Int, camera: String = "", focal35: Double = 0)
    {
        url = movie
        self.track = track
        self.time = time
        cut = nil
        self.width = width
        self.height = height
        orientation = .up
        capture = CaptureFile.known(movie)
        lens = Lens(width: width, height: height, model: camera, movie: movie.path, track: track, focalLength: 0, focalLength35: focal35)
        exposure = nil
    }

    /// The part `cut` of a photo, or all of it.
    init(_ cut: Cut?, of info: PhotoInfo)
    {
        url = info.url
        time = info.time
        track = info.track
        self.cut = cut
        orientation = info.orientation
        exposure = info.exposure
        capture = info.capture
        width = cut?.width ?? info.lens.width
        height = cut?.height ?? info.lens.height
        var lens = info.lens
        lens.isCut = cut != nil
        self.lens = lens
    }

    /// What to decode for it. The parts of one photo have it in common.
    var source: String { url.standardizedFileURL.path + (track.map { "/\($0)" } ?? "") + (time.map { "@\($0.seconds)" } ?? "") }
    public var id: String { source + (cut.map { "#\($0.side.name)" } ?? "") }

    /// The file's name, with the time for frames of a movie.
    public var name: String
    {
        let place = time.map { String(format: " at %d:%04.1f", Int($0.seconds) / 60, $0.seconds.truncatingRemainder(dividingBy: 60)) } ?? ""
        return url.lastPathComponent + (track == nil ? "" : ", second camera") + place + (cut.map { ", \($0.side.name)" } ?? "")
    }

    /// Numbers the lenses, from 0.
    static func lenses(_ infos: [PhotoInfo]) -> [Int]
    {
        var known: [Lens: Int] = [:]
        return infos.map { info in
            if let number = known[info.lens]
            {
                return number
            }
            known[info.lens] = known.count
            return known.count - 1
        }
    }

    /// Whether LiDAR measured what it shows
    public var hasDepth: Bool { cut == nil && time != nil && capture?.depth != nil && (track == nil || track == capture?.videos[0]) }

    /// What LiDAR measured, in colors: see `DepthPicture.image`. Blocks while it reads.
    public func depthImage() -> CGImage?
    {
        hasDepth ? (try? capture!.depths(at: [time!]))?[0]?.image() : nil
    }

    /// A small upright copy to show. Blocks while it reads.
    public func thumbnail(longestSide: Int) -> CGImage?
    {
        guard let cut else
        {
            return whole(longestSide: longestSide)
        }
        return whole(longestSide: longestSide * 3).flatMap { cut.show($0, longestSide: longestSide) }
    }

    func whole(longestSide: Int) -> CGImage?
    {
        if let time
        {
            return try? Movie.frames(url, track: track, [time], longestSide: longestSide)[0]
        }
        return CGImageSourceCreateWithURL(url as CFURL, nil).flatMap {
            CGImageSourceCreateThumbnailAtIndex(
                $0, 0,
                [
                    kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: longestSide
                ] as CFDictionary)
        }
    }
}
