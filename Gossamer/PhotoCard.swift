import GossamerCore
import SwiftUI
import simd

/// The selected photo, with its name and what became of it on top. More about it on demand, as that hides the splat.
struct PhotoCard: View
{
    let session: Session
    let index: Int
    @AppStorage("showsPhotoDetails") private var showsDetails = false

    /// SwiftUI may still draw the card of a photo that is gone, before it removes the card.
    var body: some View { if session.photos.indices.contains(index) { card(session.photos[index]) } }

    private func card(_ photo: PhotoInfo) -> some View
    {
        VStack(alignment: .leading, spacing: 6) {
            pictures(photo)
                .overlay(alignment: .bottomLeading) { PictureCaption(title: session.name(of: photo), status: session.status(index)) }
                .overlay(alignment: .top) { controls }
                .frame(maxHeight: 280, alignment: .topLeading).id(photo.id)
            if showsDetails
            {
                about(photo).padding(10).background(.regularMaterial, in: .rect(cornerRadius: 10))
            }
        }
        .frame(width: 250, alignment: .leading)
    }

    private func pictures(_ photo: PhotoInfo) -> some View
    {
        HStack(spacing: 4) {
            Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640, showsOrigin: false)
            if photo.hasDepth
            {
                Thumbnail(photo: photo, status: .waiting, isSelected: false, isDepth: true)
            }
        }
    }

    private var controls: some View
    {
        HStack(spacing: 8) {
            Button("Previous Photo", systemImage: "chevron.left") { session.step(-1) }.help("Previous photo (⌘←)")
            Button("Next Photo", systemImage: "chevron.right") { session.step(1) }.help("Next photo (⌘→)")
            Spacer(minLength: 4)
            Button("Info", systemImage: showsDetails ? "info.circle.fill" : "info.circle") { showsDetails.toggle() }.help("About this photo")
            Button("Close", systemImage: "xmark") { session.select(nil) }.keyboardShortcut(session.isWorking ? nil : .cancelAction)
                .help("Close")
        }
        .labelStyle(.iconOnly).buttonStyle(.plain).foregroundStyle(.white)
        .padding(.horizontal, 6).padding(.vertical, 4).background(.black.opacity(0.6), in: .rect(cornerRadius: 6)).padding(4)
    }

    private func about(_ photo: PhotoInfo) -> some View
    {
        VStack(alignment: .leading, spacing: 8) {
            if let advice
            {
                Text(advice).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            if let file = photo.capture
            {
                CaptureLabel(file: file).font(.caption).foregroundStyle(.secondary)
            }
            if let support
            {
                Text(support).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            PhotoDetails(photo: photo).id(photo.id)
        }
    }

    private var advice: String?
    {
        let status = session.status(index)
        return session.movies != nil && status == .doubtful(.fewPoints) ? Self.movieAdvice : status.advice
    }

    /// What holds its camera in place, once it has one
    private var support: String?
    {
        guard let shot = session.found?.shots.first(where: { $0.photo == index }) else
        {
            return nil
        }
        let change = simd_reduce_max(simd_max(shot.gain, 1 / shot.gain)) - 1
        let colors = change > 0.02 ? ", colors evened out by up to \(Int((change * 100).rounded()))%" : ""
        return "Held in place by \(shot.support.formatted()) \(session.movies != nil ? "matches" : "points")" + colors
    }
}
