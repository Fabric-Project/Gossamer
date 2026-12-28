import AVFoundation
import GossamerCore
import SwiftUI

/// What was recorded. The files are in the Files app too.
struct TakesView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var opened: CaptureModel.Saved?
    @State private var doomed: CaptureModel.Saved?

    var body: some View
    {
        NavigationStack {
            List {
                if !model.splats.isEmpty
                {
                    Section("Splats") { ForEach(model.splats, content: row) }
                }
                if !model.takes.isEmpty
                {
                    Section("Movies") { ForEach(model.takes, content: row) }
                }
            }
            .overlay {
                if model.takes.isEmpty, model.splats.isEmpty
                {
                    EmptyNote(title: "No Takes", symbol: "film.stack", reason: "What you record appears here.")
                }
            }
            .navigationTitle("Takes")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .confirmationDialog(
                doomed?.isSplat == true ? "Delete this splat?" : "Delete this take?",
                isPresented: Binding(get: { doomed != nil }, set: { if !$0 { doomed = nil } }), titleVisibility: .visible,
                presenting: doomed
            ) { take in
                Button("Delete", role: .destructive) { model.delete(take) }
            }
            .fullScreenCover(item: $opened) { take in
                if #available(iOS 18, *)
                {
                    SplatView(model: model, take: take)
                }
            }
        }
    }

    private func row(_ file: CaptureModel.Saved) -> some View
    {
        FileRow(file: file, open: { opened = file }).swipeActions { Button("Delete", role: .destructive) { doomed = file } }
    }
}
