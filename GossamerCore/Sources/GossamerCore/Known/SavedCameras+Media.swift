import Foundation

extension SavedCameras
{
    /// Where a photo or movie was when the cameras were saved
    public struct Media: Codable, Sendable
    {
        /// From the folder with the cameras, so that both can move together
        let relative: String
        let path: String

        /// A copy inside the folder
        init(_ url: URL, copiedTo relative: String)
        {
            path = url.standardizedFileURL.path
            self.relative = relative
        }

        init(_ url: URL, from folder: URL)
        {
            path = url.standardizedFileURL.path
            let own = url.resolvingSymlinksInPath().pathComponents
            // The folder itself isn't there yet, and links can only be followed to what is.
            let base = folder.deletingLastPathComponent().resolvingSymlinksInPath().pathComponents + [folder.lastPathComponent]
            let shared = zip(own, base).prefix { $0 == $1 }.count
            relative = ([String](repeating: "..", count: base.count - shared) + own[shared...]).joined(separator: "/")
        }

        /// Nil if it is in neither place
        func place(from folder: URL) -> URL?
        {
            [folder.appending(path: relative).standardizedFileURL, URL(fileURLWithPath: path)].first {
                FileManager.default.fileExists(atPath: $0.path)
            }
        }
    }
}
