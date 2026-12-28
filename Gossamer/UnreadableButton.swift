import Charts
import GossamerCore
import SwiftUI
import simd

/// "3 files can't be read", with their names on demand.
struct UnreadableButton: View
{
    let names: [String]
    @State private var isShown = false

    var body: some View
    {
        Button(
            "\(names.count.formatted()) \(names.count == 1 ? "file" : "files") can't be read", systemImage: "exclamationmark.triangle.fill"
        ) { isShown = true }
        .buttonStyle(.borderless).foregroundStyle(.orange)
        .popover(isPresented: $isShown) {
            ScrollView {
                Text(names.joined(separator: "\n")).font(.callout).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
            }
            .frame(width: 260).frame(maxHeight: 200)
        }
    }
}
