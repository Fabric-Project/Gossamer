import CoreMedia
import Foundation

/// What was dropped, and what can be made of it, before any of it is read in full.
public struct ImportCheck: Sendable
{
    public let photos: [URL], movies: [MovieFacts]
    /// Some of them to show
    public let samples: [PhotoInfo]
    /// Names of movies that can't be read. Photos tell later.
    public let unreadable: [String]
    /// Cameras that came along, and why they can't be read if so
    public let known: KnownCameras?
    public let camerasProblem: String?
    /// Names of photos and movies that the cameras belong to, but that are gone
    public let missing: [String]
    /// Whether only cameras were dropped, which then told where the rest is
    public let isReopened: Bool

    private static let mostSamples = 6
    /// Fewer photos or movies than this can't be placed.
    public static let fewest = 3

    /// Blocks while it reads the headers of movies. Cameras in `folders` count instead of those among `items`.
    public init(_ items: [URL], cameras folders: [URL] = [])
    {
        let own = Result { try KnownCameras.read(in: items) }
        let cameras = folders.isEmpty ? own : Result { try KnownCameras.read(in: folders) }
        let known = try? cameras.get()
        self.known = known
        if case .failure(let error) = cameras
        {
            camerasProblem = error.localizedDescription
        }
        else
        {
            camerasProblem = nil
        }
        var files = PhotoInfo.files(in: items)
        // A project still tells where its media is when other cameras replace its own.
        let source = (try? own.get()) ?? known
        let media = files.photos.isEmpty && files.movies.isEmpty ? source.flatMap { $0.saved?.findMedia(from: $0.folder) } : nil
        if let media
        {
            files = PhotoInfo.files(in: media.found)
        }
        missing = media?.missing ?? []
        // The files that a project belongs to may also come along, or be found again.
        let places = Set((known.flatMap { $0.saved?.findMedia(from: $0.folder) }?.found ?? []).map(\.standardizedFileURL.path))
        let isProject = known?.saved?.splat != nil && known?.folder.pathExtension == SavedCameras.projectExtension
        isReopened =
            folders.isEmpty
            && (media != nil || isProject && (places.isEmpty || (files.photos + files.movies).allSatisfy { places.contains($0.standardizedFileURL.path) }))
        photos = known?.choose(Self.unique(files.photos)) ?? Self.unique(files.photos)
        let urls = Self.unique(files.movies)
        let read = try! concurrentMap(urls.count) { MovieFacts(urls[$0]) }
        movies = read.compactMap { $0 }
        unreadable = zip(urls, read).filter { $0.1 == nil }.map(\.0.lastPathComponent)
        let frames = movies.prefix(Self.mostSamples).map {
            PhotoInfo(
                movie: $0.url, time: CMTime(seconds: $0.length / 2, preferredTimescale: 600), width: $0.width, height: $0.height)
        }
        let step = max(photos.count / Self.mostSamples, 1)
        let some = stride(from: 0, to: photos.count, by: step).prefix(Self.mostSamples - min(frames.count, Self.mostSamples / 2))
        samples = Array((some.compactMap { [photos] in try? PhotoInfo(photos[$0]) } + frames).prefix(Self.mostSamples))
    }

    private static func unique(_ urls: [URL]) -> [URL]
    {
        var seen = Set<String>()
        return urls.filter { seen.insert($0.standardizedFileURL.path).inserted }
    }

    /// What to read, without what is no photo or movie
    public var files: [URL] { photos + movies.map(\.url) }
    public var isEmpty: Bool { photos.isEmpty && movies.isEmpty }
    public var captures: [CaptureFile] { movies.compactMap(\.capture) }
    /// Names of movies whose phone turned while it filmed
    public var turned: [String] { movies.filter { $0.hasTurned == true }.map(\.url.lastPathComponent) }

    /// Why a kind of splat can't be made of these, in a few words. Nil if it can.
    public func obstacle(to kind: SplatKind) -> String?
    {
        switch kind
        {
        case .still:
            return movies.isEmpty && photos.count < Self.fewest ? "Needs a movie, or at least \(Self.fewest) photos." : nil
        case .moving:
            if !photos.isEmpty
            {
                return "Needs movies only, without photos."
            }
            return movies.count < Self.fewest ? "Needs at least \(Self.fewest) movies of the same moment." : nil
        }
    }
}
