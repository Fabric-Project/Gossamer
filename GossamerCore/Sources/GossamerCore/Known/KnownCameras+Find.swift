import Foundation

extension KnownCameras
{
    /// The folders with cameras among `items`, in folders among them, or next to files of them, the one with the most photos first
    public static func folders(in items: [URL]) -> [URL]
    {
        var found: Set<URL> = []
        for item in items
        {
            let isFolder = (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
            let own = isFolder ? [item] + folders(below: item) : isPart(item) ? [item.deletingLastPathComponent()] : []
            found.formUnion(own.filter(ColmapModel.isPresent).map(\.standardizedFileURL))
        }
        let counted = found.map { (folder: $0, count: ColmapModel.imageCount(in: $0)) }
        return counted.sorted { $0.count == $1.count ? $0.folder.path < $1.folder.path : $0.count > $1.count }.map(\.folder)
    }

    /// Whether any of these files or folders was dropped to tell the cameras
    public static func arePresent(in items: [URL]) -> Bool
    {
        !folders(in: items).isEmpty
    }

    /// Reads the solve with the most photos. Nil if there is none.
    public static func read(in items: [URL]) throws -> KnownCameras?
    {
        let folders = folders(in: items)
        guard let first = folders.first else
        {
            return nil
        }
        var known = try KnownCameras(first)
        let siblings = folders.dropFirst().filter { $0.deletingLastPathComponent() == first.deletingLastPathComponent() }
        known.others = siblings.map(ColmapModel.imageCount)
        return known
    }

    /// Without copies of the photos at other sizes, which COLMAP's folders often have
    public func choose(_ photos: [URL]) -> [URL]
    {
        NameMatcher.withoutCopies(photos, of: shots.map(\.name))
    }

    private static func isPart(_ file: URL) -> Bool
    {
        ["images", "cameras", "points3D"].contains(file.deletingPathExtension().lastPathComponent)
            && ["bin", "txt"].contains(file.pathExtension) || file.lastPathComponent == SavedCameras.fileName
    }

    private static func folders(below folder: URL) -> [URL]
    {
        let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
        return (files?.allObjects as? [URL] ?? []).filter(isPart).map { $0.deletingLastPathComponent() }
    }
}
