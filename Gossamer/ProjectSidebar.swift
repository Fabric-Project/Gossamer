import GossamerCore
import SwiftUI

/// What the splat is made from: its kind, how the files are read, and the files. How it is made is on the other side.
struct ProjectSidebar: View
{
    let session: Session
    @AppStorage("showsMedia") private var showsMedia = true
    @AppStorage("showsSetup") private var showsSetup = true

    private var isChoosing: Bool { if case .choosing = session.phase { !session.isReading } else { false } }

    var body: some View
    {
        List {
            if let draft = session.imported
            {
                kind(draft)
                Section("Setup", isExpanded: $showsSetup) { setup(draft).listRowSeparator(.hidden) }
            }
            Section("Media", isExpanded: $showsMedia) {
                ForEach(MediaSource.all(session.photos, areMovies: session.movies != nil)) { source($0) }
                CamerasRow(session: session, isChoosing: isChoosing)
                if !session.unreadable.isEmpty
                {
                    UnreadableButton(names: session.unreadable)
                }
            }
        }
        .listStyle(.sidebar)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            AddRemoveButtons(session: session).disabled(!isChoosing).padding(10).frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func kind(_ draft: ImportDraft) -> some View
    {
        HStack {
            Label(draft.kind.title, systemImage: draft.kind.symbol).font(.headline)
            Spacer()
            Button("Change…") { session.changeImport() }.controlSize(.small).disabled(!isChoosing)
                .help("Choose another kind of splat")
        }
    }

    @ViewBuilder private func setup(_ draft: ImportDraft) -> some View
    {
        if isChoosing { CameraSummary(session: session) }
        if let movies = session.movies
        {
            LabeledContent("Synchronization", value: Set(movies.clocks.map(\.title)).sorted().reversed().joined(separator: " and "))
            LabeledContent("Shared Length", value: String(format: "%.1f s", movies.length))
        }
        else
        {
            ImportOptions(
                lens: .init(get: { draft.lens }, set: { session.readAgain(lens: $0, frames: draft.frames) }),
                frames: .init(get: { draft.frames }, set: { session.readAgain(lens: draft.lens, frames: $0) }),
                hasMovies: draft.check.map { !$0.movies.isEmpty } ?? false, isShort: true, isDisabled: !isChoosing
            )
        }
    }

    private func source(_ source: MediaSource) -> some View
    {
        Button {
            session.select(source.pictures.first)
        } label: {
            HStack {
                Label(source.name, systemImage: source.isMovie ? "film" : "folder").lineLimit(1).truncationMode(.middle)
                Spacer()
                if session.movies == nil
                {
                    Text(source.pictures.count.formatted()).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(source.url.path)
        .contextMenu { Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([source.url]) } }
    }
}
