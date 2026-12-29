import SwiftUI

/// What another camera sees, with its name, size and frame rate.
struct PictureInPicture<Picture: View>: View
{
    let title: String
    let width, height, frameRate: Int
    var isHighlighted = false
    @ViewBuilder let picture: Picture

    var body: some View
    {
        Color.black
            .overlay { picture }
            .overlay(alignment: .top) { strip { Text(title).font(.caption2.monospaced().bold()) } }
            .overlay(alignment: .bottom) { strip { numbers } }
            .frame(width: 102, height: 136)
            .clipShape(.rect(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(isHighlighted ? .orange : .white.opacity(0.4)) }
            .contentShape(.rect)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(title), \(width) by \(height), \(frameRate) frames per second")
    }

    private var numbers: some View
    {
        VStack(alignment: .leading, spacing: 0) {
            Text("\(String(width))×\(String(height))")
            Text("\(frameRate) Hz")
        }
        .font(.caption2.monospaced())
    }

    /// Text on a dark bar from side to side
    private func strip(@ViewBuilder _ text: () -> some View) -> some View
    {
        text()
            .foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 6).padding(.vertical, 3)
            .background(.black.opacity(0.5))
    }
}
