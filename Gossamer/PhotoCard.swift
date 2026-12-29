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
                .id(photo.id)
            if showsDetails
            {
                about(photo).padding(10).frame(maxWidth: .infinity, alignment: .leading)
                    .background(.regularMaterial, in: .rect(cornerRadius: 10))
            }
        }
        .frame(width: Self.width(photo))
    }

    /// Of the pictures and what is below them. Upright pictures are narrower, so that they don't get too high.
    private static func width(_ photo: PhotoInfo) -> Double
    {
        let shape = Double(photo.width) / Double(photo.height) * (photo.hasDepth ? 2 : 1)
        return min(max(340 * shape, 190), 250)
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
        HStack(spacing: 0) {
            pair {
                control("Previous Photo", "chevron.left") { session.step(-1) }.help("Previous photo (⌘←)")
                control("Next Photo", "chevron.right") { session.step(1) }.help("Next photo (⌘→)")
            }
            Spacer(minLength: 4)
            pair {
                control("Info", showsDetails ? "info.circle.fill" : "info.circle") { showsDetails.toggle() }.help("About this photo")
                control("Close", "xmark") { session.select(nil) }.keyboardShortcut(session.isWorking ? nil : .cancelAction).help("Close")
            }
        }
        .padding(4)
    }

    /// Two buttons on a background of their own, so that the picture shows between the pairs
    private func pair(@ViewBuilder _ buttons: () -> some View) -> some View
    {
        HStack(spacing: 0) { buttons() }
            .buttonStyle(.plain).foregroundStyle(.white).padding(.horizontal, 2).background(.black.opacity(0.6), in: .rect(cornerRadius: 6))
    }

    private func control(_ title: String, _ symbol: String, _ action: @escaping () -> Void) -> some View
    {
        Button(action: action) {
            Label(title, systemImage: symbol).labelStyle(.iconOnly).frame(width: 24, height: 24).contentShape(Rectangle())
        }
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
