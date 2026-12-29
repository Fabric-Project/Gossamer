import CoreMedia
import Foundation

extension PhotoInfo
{
    /// The file's path. Frames of movies go by their time as well, as if someone had saved them as pictures.
    var savedPath: String
    {
        let camera = track == nil ? "" : "-second"
        return url.standardizedFileURL.path + (time.map { String(format: "\(camera)@%.4f.jpg", $0.seconds) } ?? "")
    }

    /// The movie it is from, and which lens
    var savedMoviePath: String { url.standardizedFileURL.path + (track == nil ? "" : "-second") }

    /// The shortest names that still tell all files apart: without the folders that they share
    static func savedNames(_ photos: [PhotoInfo], isMoving: Bool) -> [String]
    {
        shortNames(photos.map { isMoving ? $0.savedMoviePath : $0.savedPath })
    }

    static func shortNames(_ paths: [String]) -> [String]
    {
        let folders = paths.map { Array($0.split(separator: "/").dropLast()) }
        let shared = folders.dropFirst().reduce(folders.first ?? []) { shared, folder in
            Array(zip(shared, folder).prefix { $0 == $1 }.map(\.0))
        }
        return paths.map { $0.split(separator: "/").dropFirst(shared.count).joined(separator: "/") }
    }
}
