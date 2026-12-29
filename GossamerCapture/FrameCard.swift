import GossamerCore
import SwiftUI

/// One frame with what LiDAR saw. Tap it to read why it was left out, if it was.
@available(iOS 18, *) struct FrameCard: View
{
    let maker: SplatMaker
    let index: Int
    @State private var showsAdvice = false

    var body: some View
    {
        if maker.photos.indices.contains(index)
        {
            card(maker.photos[index], maker.status(index))
        }
    }

    private func card(_ photo: PhotoInfo, _ status: PhotoStatus) -> some View
    {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                showsAdvice.toggle()
            } label: {
                pictures(photo).overlay(alignment: .bottomLeading) { PictureCaption(title: title(photo), status: status) }
            }
            .buttonStyle(.plain)
            .overlay(alignment: .topTrailing) { closeButton }
            .frame(maxWidth: photo.hasDepth ? 236 : 116, maxHeight: 156, alignment: .topLeading)
            if showsAdvice, let advice = status.advice
            {
                Text(advice).font(.caption).fixedSize(horizontal: false, vertical: true).padding(8).frame(maxWidth: 236, alignment: .leading)
                    .background(.black.opacity(0.6), in: .rect(cornerRadius: 8))
            }
        }
    }

    private func pictures(_ photo: PhotoInfo) -> some View
    {
        HStack(spacing: 4) {
            Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640)
            if photo.hasDepth
            {
                Thumbnail(photo: photo, status: .waiting, isSelected: false, isDepth: true)
            }
        }
    }

    private var closeButton: some View
    {
        Button {
            maker.select(nil)
        } label: {
            Image(systemName: "xmark.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, .black.opacity(0.6)).font(.title3)
                .padding(6).contentShape(.rect)
        }
        .accessibilityLabel("Close")
    }

    private func title(_ photo: PhotoInfo) -> String
    {
        "Frame \(index + 1)" + (photo.time.map { String(format: " · %.1f s", $0.seconds) } ?? "")
    }
}
