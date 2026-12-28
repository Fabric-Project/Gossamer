import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

extension PhotoInfo
{
    /// Adds all photos and movies among `items`, and in the folders among them, to the `known` photos, in the order Finder
    /// sorts their names. Of a movie, the best frames are taken,
    /// about `frames` if given. In a folder with photos, movies are ignored, for Live Photos
    /// come with one each. Other files are ignored too; `unreadable` names files that are damaged or show things in a way that
    /// Gossamer doesn't know. `progress` may throw to stop.
    public static func collect(
        _ items: [URL], adding known: [PhotoInfo] = [], lens: LensKind = .automatic, frames: Int? = nil, progress: (Double) throws -> Void
    ) rethrows -> (photos: [PhotoInfo], unreadable: [String])
    {
        var (files, movies) = files(in: items)
        var seen = Set(known.map(\.url.standardizedFileURL.path))
        files = files.filter { seen.insert($0.standardizedFileURL.path).inserted }
        movies = movies.filter { seen.insert($0.standardizedFileURL.path).inserted }
        let new = files
        let read = try! concurrentMap(new.count) { try? PhotoInfo(new[$0]) }
        let arranged = arrange(read.compactMap { $0 }, as: lens)
        var photos = known + arranged.photos
        var unreadable = zip(new, read).filter { $0.1 == nil }.map(\.0.lastPathComponent) + arranged.unknown
        for (index, movie) in movies.enumerated()
        {
            let found = try movieFrames(movie, lens, count: frames) { try progress((Double(index) + $0) / Double(movies.count)) }
            photos += found ?? []
            unreadable += found == nil ? [movie.lastPathComponent] : []
        }
        sort(&photos)
        return (photos, unreadable)
    }

    /// Nil if the movie can't be read. Only throws what `progress` throws.
    private static func movieFrames(_ movie: URL, _ lens: LensKind, count: Int?, progress: (Double) throws -> Void) rethrows -> [PhotoInfo]?
    {
        var isStopped = false
        do
        {
            return try Movie.photos(movie, lens, count: count) { share in
                do
                {
                    try progress(share)
                }
                catch
                {
                    isStopped = true
                    throw error
                }
            }
        }
        catch
        {
            if isStopped
            {
                try progress(1) // Throws again, as whoever stopped still wants to
                return []
            }
            Logger(subsystem: "graphics.fabric.gossamer", category: "photos").error(
                "\(movie.lastPathComponent, privacy: .public): \("\(error)", privacy: .public)")
            #if DEBUG
                print("[photos] \(movie.lastPathComponent): \(error)")
            #endif
            return nil
        }
    }

    /// The photos and movies among files and in folders. Movies in folders only count if there are no photos.
    public static func files(in items: [URL]) -> (photos: [URL], movies: [URL])
    {
        var photos: [URL] = []
        var movies: [URL] = []
        for item in items
        {
            let isFolder = (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
            let files = isFolder ? contents(of: item) : [item]
            let images = files.filter { isFile($0, .image) }
            photos += images
            movies += images.isEmpty ? files.filter { isFile($0, .movie) } : []
        }
        return (photos, movies)
    }

    private static func isFile(_ url: URL, _ type: UTType) -> Bool
    {
        UTType(filenameExtension: url.pathExtension)?.conforms(to: type) ?? false
    }

    private static func contents(of folder: URL) -> [URL]
    {
        let files = FileManager.default.enumerator(
            at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles, .skipsPackageDescendants])
        return files?.allObjects as? [URL] ?? []
    }

    /// Groups `indices` by the photo or movie frame that they were cut from, in the order in which each first appears. Sides of one panorama or
    /// fisheye photo overlap, so keeping one of them out of training only means something without the others.
    public static func wholePhotos(_ photos: [PhotoInfo], among indices: [Int]) -> [[Int]]
    {
        var groups: [[Int]] = []
        var groupOfSource: [String: Int] = [:]
        for index in indices
        {
            let source = photos[index].source
            if let group = groupOfSource[source]
            {
                groups[group].append(index)
                continue
            }
            groupOfSource[source] = groups.count
            groups.append([index])
        }
        return groups
    }

    private static func sort(_ photos: inout [PhotoInfo])
    {
        photos.sort {
            let order = $0.url.path.localizedStandardCompare($1.url.path)
            guard order == .orderedSame else
            {
                return order == .orderedAscending
            }
            let a = $0.time ?? .zero
            let b = $1.time ?? .zero
            return a == b ? $0.cut?.side.rawValue ?? 0 < $1.cut?.side.rawValue ?? 0 : a < b
        }
    }

    public static func collect(_ items: [URL], adding known: [PhotoInfo] = [], lens: LensKind = .automatic, frames: Int? = nil) -> (
        photos: [PhotoInfo], unreadable: [String]
    )
    {
        collect(items, adding: known, lens: lens, frames: frames) { _ in }
    }

    /// The same photos, taken with another kind of lens than thought.
    public static func changed(_ photos: [PhotoInfo], to lens: LensKind) -> [PhotoInfo]
    {
        var seen = Set<String>()
        var result = arrange(photos.filter { seen.insert($0.source).inserted }.map { PhotoInfo(nil, of: $0) }, as: lens).photos
        sort(&result)
        return result
    }

    /// Cuts flat pictures from panoramas and fisheye photos among whole ones. What the files say decides, then how some photos of each lens
    /// look. `unknown` names files that need something else.
    static func arrange(_ photos: [PhotoInfo], as kind: LensKind) -> (photos: [PhotoInfo], unknown: [String])
    {
        let labels = kind == .automatic ? labels(photos) : [:]
        var result: [PhotoInfo] = []
        var unknown = Set<String>()
        for (lens, all) in Dictionary(grouping: photos, by: \.lens)
        {
            unknown.formUnion(all.filter { labels[$0.url] == .unknown }.map(\.url.lastPathComponent))
            let unlabeled = cuts(lens, all.filter { labels[$0.url] == nil }, as: kind)
            for photo in all where labels[photo.url] != .unknown
            {
                let cuts = labels[photo.url] == .panorama ? Panorama.cuts(width: lens.width) : unlabeled
                result += cuts.isEmpty ? [photo] : cuts.map { PhotoInfo($0, of: photo) }
            }
        }
        return (result, unknown.sorted())
    }

    /// What the files say about how they show the scene
    private static func labels(_ photos: [PhotoInfo]) -> [URL: Projection]
    {
        let urls = Array(Set(photos.map(\.url)))
        let movies = Set(photos.filter { $0.time != nil }.map(\.url))
        let read = try! concurrentMap(urls.count) { i -> Projection? in
            movies.contains(urls[i]) ? Projection.read(movie: urls[i]) : Projection.read(photo: urls[i])
        }
        return Dictionary(uniqueKeysWithValues: zip(urls, read).compactMap { url, label in label.map { (url, $0) } })
    }

    /// The flat pictures to cut from each photo of a lens that the files say nothing about, or none if they are flat already
    private static func cuts(_ lens: Lens, _ photos: [PhotoInfo], as kind: LensKind) -> [Cut]
    {
        guard !photos.isEmpty else
        {
            return []
        }
        if isPanorama(lens, photos, as: kind)
        {
            return Panorama.cuts(width: lens.width)
        }
        return fisheye(lens, photos, as: kind)?.cuts() ?? []
    }

    private static func isPanorama(_ lens: Lens, _ photos: [PhotoInfo], as kind: LensKind) -> Bool
    {
        guard abs(lens.width - 2 * lens.height) <= 2, kind == .automatic else
        {
            return kind == .panorama && abs(lens.width - 2 * lens.height) <= 2
        }
        let seen = look(at: photos) { Panorama.isOne(width: lens.width, height: lens.height, small: $0) ? true : nil }
        return seen.count { $0 != nil } * 2 > seen.count
    }

    private static func fisheye(_ lens: Lens, _ photos: [PhotoInfo], as kind: LensKind) -> Fisheye?
    {
        guard kind == .fisheye || kind == .automatic else
        {
            return nil
        }
        let circles = look(at: photos) { Fisheye.Circle(in: $0) }.compactMap { $0 }.sorted { $0.radius < $1.radius }
        let isCircle = circles.count * 2 > min(3, photos.count)
        let name = lens.model.lowercased()
        let isNamed = ["fisheye", "fish-eye", "fish eye"].contains { name.contains($0) }
        guard kind == .fisheye || isCircle || isNamed else
        {
            return nil
        }
        let size = Float(lens.width)
        let circle = isCircle ? circles[circles.count / 2] : nil
        return Fisheye(
            width: lens.width, height: lens.height, circle: circle.map { .init(middle: $0.middle * size, radius: $0.radius * size) },
            focal35: lens.focalLength35)
    }

    /// What `see` finds in up to 3 of the photos, evenly spaced
    private static func look<Found: Sendable>(at photos: [PhotoInfo], _ see: @Sendable (CGImage) -> Found?) -> [Found?]
    {
        let count = min(3, photos.count)
        let some = (0..<count).map { (k: Int) -> PhotoInfo in photos[(2 * k + 1) * photos.count / (2 * count)] }
        return try! concurrentMap(count) { i -> Found? in some[i].whole(longestSide: 512).flatMap(see) }
    }
}
