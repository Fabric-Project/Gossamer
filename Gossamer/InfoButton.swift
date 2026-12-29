import Charts
import GossamerCore
import SwiftUI

/// Explains a setting in a small window of its own.
struct InfoButton: View
{
    let title, text: String
    @State private var isShown = false

    var body: some View
    {
        Button("About \(title)", systemImage: "info.circle") { isShown = true }
            .labelStyle(.iconOnly).buttonStyle(.borderless).foregroundStyle(.secondary)
            .popover(isPresented: $isShown, arrowEdge: .leading) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(title).font(.headline)
                    Text(text).font(.callout).fixedSize(horizontal: false, vertical: true)
                }
                .padding(14).frame(width: 260, alignment: .leading)
                .presentationCompactAdaptation(.popover) // Not a sheet on an iPhone
            }
    }
}
