import SwiftUI

/// The title of a setting with a button that explains it: in a window of its own on a Mac, and below the title on a phone, which has no room
/// next to the button.
struct InfoHeader<Label: View>: View
{
    let title, text: String
    @ViewBuilder let label: Label
    @State private var isShown = false

    var body: some View
    {
        #if os(macOS)
            HStack {
                label
                InfoButton(title: title, text: text)
            }
        #else
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    label
                    infoButton
                }
                if isShown
                {
                    Text(text).font(.callout).fixedSize(horizontal: false, vertical: true).transition(.opacity)
                }
            }
        #endif
    }

    #if !os(macOS)
        private var infoButton: some View
        {
            Button("About \(title)", systemImage: isShown ? "info.circle.fill" : "info.circle") { withAnimation { isShown.toggle() } }
                .labelStyle(.iconOnly).buttonStyle(.borderless).foregroundStyle(.secondary)
        }
    #endif
}
