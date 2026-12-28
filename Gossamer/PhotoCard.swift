import GossamerCore
import SwiftUI
import simd

/// The selected photo, and what became of it.
struct PhotoCard: View
{
    let session: Session
    let index: Int

    /// SwiftUI may still draw the card of a photo that is gone, before it removes the card.
    var body: some View { if session.photos.indices.contains(index) { card(session.photos[index]) } }

    private func card(_ photo: PhotoInfo) -> some View
    {
        let status = session.status(index)
        let shot = session.found?.shots.first { $0.photo == index }
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Button("Previous Photo", systemImage: "chevron.left") { session.step(-1) }.help("Previous photo (⌘←)")
                Button("Next Photo", systemImage: "chevron.right") { session.step(1) }.help("Next photo (⌘→)")
                Text(session.name(of: photo)).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 4)
                Button("Close", systemImage: "xmark") { session.select(nil) }.keyboardShortcut(session.isWorking ? nil : .cancelAction)
                    .help("Close")
            }
            .labelStyle(.iconOnly).buttonStyle(.borderless)
            HStack(spacing: 6) {
                Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640)
                if photo.hasDepth
                {
                    Thumbnail(photo: photo, status: .waiting, isSelected: false, isDepth: true)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: 280).id(photo.id)
            if let file = photo.capture
            {
                CaptureLabel(file: file).font(.caption).foregroundStyle(.secondary)
            }
            if let symbol = status.symbol
            {
                Label(status.title, systemImage: symbol).font(.callout.weight(.semibold)).foregroundStyle(status.color)
            }
            if let advice = session.movies != nil && status == .doubtful(.fewPoints) ? Self.movieAdvice : status.advice
            {
                Text(advice).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            if let shot
            {
                let change = simd_reduce_max(simd_max(shot.gain, 1 / shot.gain)) - 1
                Text(
                    "Held in place by \(shot.support.formatted()) \(session.movies != nil ? "matches" : "points")"
                        + (change > 0.02 ? ", colors evened out by up to \(Int((change * 100).rounded()))%" : "")
                )
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            PhotoDetails(photo: photo).id(photo.id)
        }
        .padding(10).frame(width: 250).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}
