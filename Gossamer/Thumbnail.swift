import GossamerCore
import SwiftUI

/// A photo or frame, marked by what became of it.
struct Thumbnail: View
{
    let photo: PhotoInfo
    let status: PhotoStatus
    let isSelected: Bool
    var longestSide = 320
    /// Shows what LiDAR measured instead
    var isDepth = false
    /// Whether a mark tells that Gossamer Capture made it. It would be in the way of a caption.
    var showsOrigin = true
    @State private var image: CGImage?

    /// Reading blocks, so it stays away from Swift's own threads.
    private static let queue = {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 4
        queue.qualityOfService = .utility
        return queue
    }()

    private var isLeftOut: Bool { if case .leftOut = status { true } else { false } }

    var body: some View
    {
        Color.secondary.opacity(0.12)
            .aspectRatio(Double(photo.width) / Double(photo.height), contentMode: .fit)
            .overlay { if let image { Image(decorative: image, scale: 1).resizable() } }
            .opacity(isLeftOut ? 0.45 : 1)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay {
                if isSelected
                {
                    RoundedRectangle(cornerRadius: 6).strokeBorder(.blue, lineWidth: 3)
                }
                else if status.symbol != nil
                {
                    RoundedRectangle(cornerRadius: 6).strokeBorder(status.color, lineWidth: status.needsAttention ? 2 : 1)
                }
            }
            .overlay(alignment: .bottomTrailing) {
                if let symbol = status.symbol, !isDepth
                {
                    Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13))
                        .padding(5).shadow(radius: 1)
                }
            }
            #if os(macOS) // On the phone, all are from Gossamer Capture.
                .overlay(alignment: .bottomLeading) {
                    if photo.capture != nil, !isDepth, showsOrigin
                    {
                        Image(systemName: CaptureLabel.symbol).font(.system(size: 11)).foregroundStyle(.white).padding(5).shadow(radius: 1)
                    }
                }
            #endif
            .contentShape(Rectangle())
            .accessibilityLabel(isDepth ? "\(photo.name), LiDAR depth" : photo.name)
            .accessibilityValue(status.title)
            .help(
                isDepth
                    ? "How far LiDAR says things are: red is near, blue is 5 meters away, black is unknown"
                    : status.title.isEmpty ? photo.name : "\(photo.name)\n\(status.title)"
            )
            .task(id: photo.id) { // Keeps the old picture until the new one is there
                let new = await SmallPictures.picture(of: photo.url, "\(photo.id) \(isDepth ? "depth" : "\(longestSide)")") {
                    await withCheckedContinuation { done in
                        Self.queue.addOperation { [photo, longestSide, isDepth] in
                            done.resume(returning: isDepth ? photo.depthImage() : photo.thumbnail(longestSide: longestSide))
                        }
                    }
                }
                if !Task.isCancelled
                {
                    image = new
                }
            }
    }
}
