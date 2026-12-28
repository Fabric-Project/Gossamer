import Foundation
import simd

/// What Gossamer keeps next to COLMAP's files, for those have no place for it: `gossamer.json`. With it, the folder is all that is needed to go
/// on later: it knows where the photos or movies are, how they were used, and with which settings.
public struct SavedCameras: Codable, Sendable
{
    static let fileName = "gossamer.json"
    /// Of folders that look like one file
    public static let projectExtension = "gossamer"
    private static let newestVersion = 1

    var version = newestVersion
    public var kind: String
    /// Photos and movies, as paths from the folder with the cameras, and as they were
    public var media: [Media]
    var pictures: [Picture]
    var leftOut: [String]
    var medianError: Float
    var leastSupport: Int
    /// Moves the files' space into ours. Nil if they are the same.
    var placement: Placement?
    public var use: Use
    /// Only in a project whose splat was finished
    public var splat: SavedSplat?

    /// Nil if another tool wrote the folder
    static func read(from folder: URL) throws -> SavedCameras?
    {
        guard let data = try? Data(contentsOf: folder.appending(path: fileName)) else
        {
            return nil
        }
        guard let saved = try? JSONDecoder().decode(SavedCameras.self, from: data) else
        {
            throw GossamerError.scene("\(folder.lastPathComponent)/\(fileName) can't be read")
        }
        guard saved.version <= newestVersion else
        {
            throw GossamerError.scene("\(folder.lastPathComponent) was saved by a newer Gossamer")
        }
        return saved
    }

    func write(to folder: URL) throws
    {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(self).write(to: folder.appending(path: Self.fileName))
    }

    /// Where the photos and movies are now, and the names of those that are gone
    public func findMedia(from folder: URL) -> (found: [URL], missing: [String])
    {
        let places = media.map { ($0, $0.place(from: folder)) }
        return (places.compactMap(\.1), places.filter { $0.1 == nil }.map { ($0.0.path as NSString).lastPathComponent })
    }
}
