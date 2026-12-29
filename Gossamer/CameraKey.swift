import Foundation
import GossamerCore

/// All that found cameras depend on. As long as it stays the same, there is no need to look for them again.
struct CameraKey: Hashable
{
    private let pictures: [String]
    private let changed: [Date?]
    private let lens: LensKind
    private let matches: MatchCount?
    private let retries: Int?
    private let starts: [Double]

    @MainActor init(_ session: Session)
    {
        let movies = session.movies
        // Of movies, only their start counts, not which part is used.
        pictures = movies.map { set in zip(set.movies, set.tracks).map { $0.path + ($1.map { "/\($0)" } ?? "") } } ?? session.photos.map(\.id)
        changed = Set(movies?.movies ?? session.photos.map(\.url)).sorted { $0.path < $1.path }.map {
            (try? FileManager.default.attributesOfItem(atPath: $0.path)[.modificationDate]) as? Date
        }
        lens = session.imported?.lens ?? .automatic
        matches = movies == nil ? session.matches : nil
        retries = movies == nil ? session.retries : nil
        starts = movies?.starts ?? []
    }
}
