import SwiftUI

/// What another camera sees, with its name and size.
struct PictureInPicture<Picture: View>: View
{
    let title: String
    let width, height: Int
    var isHighlighted = false
    @ViewBuilder let picture: Picture

    var body: some View
    {
        Color.black
            .overlay { picture }
            .overlay(alignment: .bottom) { caption }
            .frame(width: 102, height: 136)
            .clipShape(.rect(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(isHighlighted ? .orange : .white.opacity(0.4)) }
            .contentShape(.rect)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(title), \(width) by \(height)")
    }

    private var caption: some View
    {
        VStack(alignment: .leading, spacing: 0) {
            Text(title).font(.caption2.bold())
            Text("\(String(width)) × \(String(height))").font(.caption2.monospacedDigit())
        }
        .foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 6).padding(.vertical, 3)
        .background(.black.opacity(0.5))
    }
}
