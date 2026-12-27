import SwiftUI

/// What was recorded. The files are in the Files app too.
struct TakesView: View {
    let model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var opened: CaptureModel.Saved?
    @State private var doomed: CaptureModel.Saved?

    var body: some View {
        NavigationStack {
            List {
                if !model.splats.isEmpty { Section("Splats") { ForEach(model.splats, content: row) } }
                if !model.takes.isEmpty { Section("Movies") { ForEach(model.takes, content: row) } }
            }
            .overlay { if model.takes.isEmpty, model.splats.isEmpty { ContentUnavailableView("No Takes", systemImage: "film.stack", description: Text("What you record appears here.")) } }
            .navigationTitle("Takes")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .confirmationDialog(doomed?.isSplat == true ? "Delete this splat?" : "Delete this take?", isPresented: Binding(get: { doomed != nil }, set: { if !$0 { doomed = nil } }), titleVisibility: .visible, presenting: doomed) { take in
                Button("Delete", role: .destructive) { model.delete(take) }
            }
            .fullScreenCover(item: $opened) { SplatView(model: model, take: $0) }
        }
    }

    private func row(_ file: CaptureModel.Saved) -> some View {
        HStack {
            VStack(alignment: .leading) {
                Text(file.date, format: .dateTime.day().month().hour().minute().second())
                Text(file.bytes, format: .byteCount(style: .file)).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !file.isSplat { Button("Make Splat") { opened = file }.buttonStyle(.bordered) }
            ShareLink(item: file.url) { Image(systemName: "square.and.arrow.up") }.buttonStyle(.borderless).accessibilityLabel("Share")
        }
        .swipeActions { Button("Delete", role: .destructive) { doomed = file } }
    }
}
