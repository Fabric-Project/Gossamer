import Foundation
import GossamerCore

/// A movie, or a folder of photos, and which pictures came from it
struct MediaSource: Identifiable
{
    let url: URL, isMovie: Bool
    private(set) var pictures: [Int]
    var id: URL { url }
    var name: String { url.lastPathComponent }

    /// In the order in which they first appear
    static func all(_ photos: [PhotoInfo], areMovies: Bool) -> [MediaSource]
    {
        var sources: [MediaSource] = []
        var places: [URL: Int] = [:]
        for (index, photo) in photos.enumerated()
        {
            let isMovie = areMovies || photo.time != nil
            let url = isMovie ? photo.url : photo.url.deletingLastPathComponent()
            if let place = places[url]
            {
                sources[place].pictures.append(index)
            }
            else
            {
                places[url] = sources.count
                sources.append(MediaSource(url: url, isMovie: isMovie, pictures: [index]))
            }
        }
        return sources
    }
}
