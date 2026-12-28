import Charts
import GossamerCore
import SwiftUI
import simd

/// Small pictures that were shown before, so that scrolling back or opening a list again reads no files. Gives up the oldest when memory is short.
@MainActor enum SmallPictures
{
    private static let kept = {
        let cache = NSCache<NSString, CGImage>()
        cache.totalCostLimit = 200 << 20
        return cache
    }()

    /// `name` says which picture of the file it is. A file that changed has none yet.
    static func picture(of url: URL, _ name: String, read: () async -> CGImage?) async -> CGImage?
    {
        let changed = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let key = "\(url.path) \(changed) \(name)" as NSString
        if let known = kept.object(forKey: key)
        {
            return known
        }
        guard let new = await read() else
        {
            return nil
        }
        kept.setObject(new, forKey: key, cost: new.bytesPerRow * new.height)
        return new
    }
}
