import SwiftUI

/// What was recorded. The files are in the Files app too.
struct TakesView: View {
    let model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var opened: CaptureModel.Saved?
    @State private var doomed: CaptureModel.Saved?

    var body: some View {
        NavigationStack {
            List(model.takes) { take in
                HStack {
                    VStack(alignment: .leading) {
                        Text(take.date, format: .dateTime.day().month().hour().minute().second())
                        Text(take.bytes, format: .byteCount(style: .file)).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Make Splat") { opened = take }.buttonStyle(.bordered)
                    ShareLink(item: take.url) { Image(systemName: "square.and.arrow.up") }.buttonStyle(.borderless).accessibilityLabel("Share")
                }
                .swipeActions { Button("Delete", role: .destructive) { doomed = take } }
            }
            .overlay { if model.takes.isEmpty { ContentUnavailableView("No Takes", systemImage: "film.stack", description: Text("What you record appears here.")) } }
            .navigationTitle("Takes")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .confirmationDialog("Delete this take?", isPresented: Binding(get: { doomed != nil }, set: { if !$0 { doomed = nil } }), titleVisibility: .visible, presenting: doomed) { take in
                Button("Delete", role: .destructive) { model.delete(take) }
            }
            .fullScreenCover(item: $opened) { SplatView(model: model, take: $0) }
        }
    }
}
