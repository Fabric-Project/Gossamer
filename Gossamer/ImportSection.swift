import SwiftUI

/// One of the things to decide or know before files are read, under a title of its own
struct ImportSection<Content: View>: View
{
    static var margin: Double { 14 }

    let title: String
    /// Whether the content needs a panel to hold it together
    var isBoxed = true
    @ViewBuilder let content: Content

    var body: some View
    {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.subheadline.weight(.semibold)).foregroundStyle(.secondary).accessibilityAddTraits(.isHeader)
            if isBoxed
            {
                VStack(alignment: .leading, spacing: 12) { content }
                    .padding(Self.margin).frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 10))
                    .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(.separator) }
            }
            else
            {
                content
            }
        }
    }
}
