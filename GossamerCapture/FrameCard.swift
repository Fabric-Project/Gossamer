import GossamerCore
import SwiftUI

/// One frame, and why it was left out if it was
@available(iOS 18, *) struct FrameCard: View
{
    let maker: SplatMaker
    let index: Int

    var body: some View { if maker.photos.indices.contains(index) { card(maker.photos[index], maker.status(index)) } }

    private func card(_ photo: PhotoInfo, _ status: PhotoStatus) -> some View
    {
        HStack(alignment: .top, spacing: 10) {
            HStack(spacing: 4) {
                Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640)
                if photo.hasDepth
                {
                    Thumbnail(photo: photo, status: .waiting, isSelected: false, isDepth: true)
                }
            }
            .frame(maxWidth: photo.hasDepth ? 200 : 120, maxHeight: 170)
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Frame \(index + 1)" + (photo.time.map { String(format: ", %.1f s", $0.seconds) } ?? "")).font(
                        .callout.weight(.medium)
                    ).monospacedDigit()
                    Spacer()
                    Button("Close", systemImage: "xmark") { maker.select(nil) }.labelStyle(.iconOnly)
                }
                if photo.hasDepth
                {
                    Text("LiDAR: red is near, blue is 5 m away, black is unknown.").font(.caption).foregroundStyle(.secondary)
                }
                if let symbol = status.symbol
                {
                    Label(status.title, systemImage: symbol).font(.callout.weight(.semibold)).foregroundStyle(status.color)
                }
                if let advice = status.advice
                {
                    Text(advice).font(.caption).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(10).background(.regularMaterial, in: .rect(cornerRadius: 12))
    }
}
