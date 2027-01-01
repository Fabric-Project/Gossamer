import SwiftUI

/// What was recorded, and the splats made of it. The files are in the Files app too.
struct CameraRollView: View
{
    @ObservedObject var model: CaptureModel
    @State private var doomed: CaptureModel.Saved?

    var body: some View
    {
        NavigationStack {
            let groups = model.sessionGroups
            let grouped = Set(groups.flatMap { $0.files.map(\.url) })
            List {
                if model.part != .following { SendShootSection(model: model) }
                if model.part == .leading, !model.phones.isEmpty { FollowerCleanupSection(model: model) }
                if model.checkingFiles { ProgressView("Checking local copies…") }
                if let issue = model.storageIssue { Text(issue).foregroundStyle(.orange) }
                if !groups.isEmpty
                {
                    Section("Sessions") {
                        ForEach(groups) { group in
                            SessionFilesView(model: model, group: group, row: row)
                        }
                    }
                }
                section("On This iPhone", model.takes.filter { !grouped.contains($0.url) })
                section("Splats", model.splats)
                if model.latest == nil
                {
                    EmptyNote(title: "No Captures", symbol: "photo.on.rectangle", reason: "What you record appears here.")
                }
            }
            .disabled(model.checkingFiles)
            .navigationTitle("Camera Roll")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Camera") { model.showsCameraRoll = false }.disabled(model.checkingFiles) }
            }
            .confirmationDialog(
                doomed?.isSplat == true ? "Delete this splat?" : "Delete this capture?",
                isPresented: Binding(get: { doomed != nil }, set: { if !$0 { doomed = nil } }), titleVisibility: .visible,
                presenting: doomed
            ) { file in
                Button("Delete", role: .destructive) { model.delete(file) }
            }
            .fullScreenCover(item: $model.opened, content: opened)
        }
    }

    @ViewBuilder private func opened(_ file: CaptureModel.Saved) -> some View
    {
        if #available(iOS 18, *)
        {
            if file.isSplat
            {
                SavedSplatView(splat: file)
            }
            else
            {
                SplatView(model: model, take: file)
            }
        }
    }

    @ViewBuilder private func section(_ title: String, _ files: [CaptureModel.Saved]) -> some View
    {
        if !files.isEmpty
        {
            Section(title) { ForEach(files, content: row) }
        }
    }

    private func row(_ file: CaptureModel.Saved) -> some View
    {
        Button {
            model.opened = file
        } label: {
            FileRow(file: file)
        }
        .disabled(!CaptureModel.makesSplats)
        .accessibilityHint(file.isSplat ? "Shows the splat" : "Makes a splat")
        .swipeActions {
            Button("Delete", systemImage: "trash", role: .destructive) { doomed = file }
            ShareLink(item: file.url).tint(.blue)
        }
        .contextMenu {
            ShareLink(item: file.url)
            Button("Delete", systemImage: "trash", role: .destructive) { doomed = file }
        }
    }
}
