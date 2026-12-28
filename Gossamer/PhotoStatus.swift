import GossamerCore
import SwiftUI

/// What became of a photo.
enum PhotoStatus: Equatable {
    /// Not known yet.
    case waiting
    case used
    /// Has a camera, but was kept out of training, to compare the splat with it.
    case heldOut
    /// Used, but it may harm the splat.
    case doubtful(Reconstruction.Doubt)
    case leftOut(LeftOut.Reason)

    var needsAttention: Bool { switch self { case .waiting, .used, .heldOut: false; case .doubtful, .leftOut: true } }
}

extension PhotoStatus {
    var symbol: String? {
        switch self {
        case .waiting: nil
        case .used: "checkmark.circle.fill"
        case .heldOut: "eye.slash.circle.fill"
        case .doubtful: "exclamationmark.triangle.fill"
        case .leftOut: "xmark.circle.fill"
        }
    }

    var color: Color { switch self { case .waiting: .secondary; case .used: .green; case .heldOut: .blue; case .doubtful: .orange; case .leftOut: .red } }

    var title: String {
        switch self {
        case .waiting: ""
        case .used: "Used"
        case .heldOut: "Held out: not trained on"
        case .doubtful(.fewPoints): "Used, but loosely placed"
        case .doubtful(.exposure): "Used, but exposed differently"
        case .leftOut(.onlyMatchesLeftOut): "Left out: cut off from the rest"
        case .leftOut(.noMatches): "Left out: no overlap"
        case .leftOut(.unclear): "Left out: place unclear"
        case .leftOut(.noDetail): "Left out: too little detail"
        }
    }

    var advice: String? {
        switch self {
        case .waiting, .used: nil
        case .heldOut: "The splat never learned from it, so it tells how good new views look. It still helped to place the cameras."
        case .doubtful(.fewPoints): "It shares little with the other photos, so its camera may be slightly off. More photos nearby would help."
        case .doubtful(.exposure): "It is more than twice as bright or dark as the others. Gossamer evened that out, but some detail is lost. Lock the exposure when you can."
        case .leftOut(.onlyMatchesLeftOut): "It overlaps with a few photos, but those are cut off from the others too. Photos taken in between would connect them."
        case .leftOut(.noMatches): "No other photo shows enough of the same things. Take more photos nearby, with small steps in between."
        case .leftOut(.unclear): "It shares some details with the others, but not enough to agree on one place. That happens when things look alike, or with too few photos nearby."
        case .leftOut(.noDetail): "Blurry, dark, or of something plain, like a bare wall. Hold the camera steady, or include something with texture."
        }
    }
}

extension Reconstruction {
    /// What became of each of the `count` photos, of which those in `held` were kept out of training.
    func statuses(of count: Int, held: Set<Int>) -> [PhotoStatus] {
        var statuses = [PhotoStatus](repeating: .waiting, count: count)
        for shot in shots { statuses[shot.photo] = held.contains(shot.photo) ? .heldOut : doubt(shot).map { .doubtful($0) } ?? .used }
        for photo in leftOut { statuses[photo.photo] = .leftOut(photo.reason) }
        return statuses
    }
}

/// Says that Gossamer Capture made a movie, and what is in it.
struct CaptureLabel: View {
    let file: CaptureFile
    static let symbol = "iphone.gen3"

    var body: some View {
        Label("Gossamer Capture" + (file.contents.isEmpty ? "" : ": \(file.contents)"), systemImage: Self.symbol)
            .help("Filmed with \(file.info.phoneName) (\(file.info.model)). Its motion helps to place the cameras, and LiDAR's depth helps the splat.")
    }
}

/// Small pictures that were shown before, so that scrolling back or opening a list again reads no files. Gives up the oldest when memory is short.
@MainActor enum SmallPictures {
    private static let kept = { let cache = NSCache<NSString, CGImage>(); cache.totalCostLimit = 200 << 20; return cache }()

    /// `name` says which picture of the file it is. A file that changed has none yet.
    static func picture(of url: URL, _ name: String, read: () async -> CGImage?) async -> CGImage? {
        let changed = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let key = "\(url.path) \(changed) \(name)" as NSString
        if let known = kept.object(forKey: key) { return known }
        guard let new = await read() else { return nil }
        kept.setObject(new, forKey: key, cost: new.bytesPerRow * new.height)
        return new
    }
}

/// One picture in a list of photos: the photo, or next to it what LiDAR measured, if it did
struct PhotoTile: Hashable {
    var photo: Int, isDepth = false

    static func all(_ shown: [Int], of photos: [PhotoInfo]) -> [PhotoTile] {
        shown.flatMap { i in photos.indices.contains(i) && photos[i].hasDepth ? [PhotoTile(photo: i), PhotoTile(photo: i, isDepth: true)] : [PhotoTile(photo: i)] }
    }
}

/// A photo or frame, marked by what became of it.
struct Thumbnail: View {
    let photo: PhotoInfo
    let status: PhotoStatus
    let isSelected: Bool
    var longestSide = 320
    /// Shows what LiDAR measured instead
    var isDepth = false
    @State private var image: CGImage?

    /// Reading blocks, so it stays away from Swift's own threads.
    private static let queue = {
        let queue = OperationQueue()
        (queue.maxConcurrentOperationCount, queue.qualityOfService) = (4, .utility)
        return queue
    }()

    private var isLeftOut: Bool { if case .leftOut = status { true } else { false } }

    var body: some View {
        Color.secondary.opacity(0.12)
            .aspectRatio(Double(photo.width) / Double(photo.height), contentMode: .fit)
            .overlay { if let image { Image(decorative: image, scale: 1).resizable() } }
            .opacity(isLeftOut ? 0.45 : 1)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay {
                if isSelected { RoundedRectangle(cornerRadius: 6).strokeBorder(.blue, lineWidth: 3) }
                else if status.symbol != nil { RoundedRectangle(cornerRadius: 6).strokeBorder(status.color, lineWidth: status.needsAttention ? 2 : 1) }
            }
            .overlay(alignment: .bottomTrailing) {
                if let symbol = status.symbol, !isDepth { Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13)).padding(5).shadow(radius: 1) }
            }
            #if os(macOS) // On the phone, all are from Gossamer Capture.
            .overlay(alignment: .bottomLeading) {
                if photo.capture != nil, !isDepth { Image(systemName: CaptureLabel.symbol).font(.system(size: 11)).foregroundStyle(.white).padding(5).shadow(radius: 1) }
            }
            #endif
            .contentShape(Rectangle())
            .accessibilityLabel(isDepth ? "\(photo.name), LiDAR depth" : photo.name)
            .accessibilityValue(status.title)
            .help(isDepth ? "How far LiDAR says things are: red is near, blue is 5 meters away, black is unknown" : status.title.isEmpty ? photo.name : "\(photo.name)\n\(status.title)")
            .task(id: photo.id) { // Keeps the old picture until the new one is there
                let new = await SmallPictures.picture(of: photo.url, "\(photo.id) \(isDepth ? "depth" : "\(longestSide)")") {
                    await withCheckedContinuation { done in
                        Self.queue.addOperation { [photo, longestSide, isDepth] in done.resume(returning: isDepth ? photo.depthImage() : photo.thumbnail(longestSide: longestSide)) }
                    }
                }
                if !Task.isCancelled { image = new }
            }
    }
}
