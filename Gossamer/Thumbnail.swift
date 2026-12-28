import Charts
import GossamerCore
import SwiftUI
import simd

struct Thumbnail: View
{
    let photo: PhotoInfo
    let status: PhotoStatus
    let isSelected: Bool
    var longestSide = 320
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
                if let symbol = status.symbol
                {
                    Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13))
                        .padding(5).shadow(radius: 1)
                }
            }
            .contentShape(Rectangle())
            .accessibilityLabel(photo.name)
            .accessibilityValue(status.title)
            .help(status.title.isEmpty ? photo.name : "\(photo.name)\n\(status.title)")
            .task {
                image = await SmallPictures.picture(of: photo.url, "\(photo.id) \(longestSide)") {
                    await withCheckedContinuation { done in
                        Self.queue.addOperation { [photo, longestSide] in done.resume(returning: photo.thumbnail(longestSide: longestSide))
                        }
                    }
                }
            }
    }
}
