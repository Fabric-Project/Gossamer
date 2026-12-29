import GossamerCore
import SwiftUI

/// Between dropping files and working with them: what they are, what can be made of them, and what has to be known first.
struct ImportScreen: View
{
    let session: Session
    @Bindable var draft: ImportDraft

    @State private var contentHeight = 0.0
    private static let width = 580.0

    var body: some View
    {
        VStack(spacing: 24) {
            // Only as high as it has to be, so that all of it sits in the middle of the window.
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    header
                    HStack(spacing: 12) { ForEach(SplatKind.allCases, id: \.self) { KindCard(draft: draft, kind: $0) } }
                        .fixedSize(horizontal: false, vertical: true)
                    notes
                    options.disabled(session.isReading)
                }
                .frame(width: Self.width)
                .onGeometryChange(for: Double.self) {
                    $0.size.height
                } action: {
                    contentHeight = $0
                }
            }
            .scrollBounceBehavior(.basedOnSize).frame(width: Self.width).frame(maxHeight: contentHeight)
            footer.frame(width: Self.width)
        }
        .padding(.vertical, 24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    /// All of them fit in one row.
    private static func thumbnailWidth(_ count: Int) -> Double
    {
        min((width - 6 * Double(count - 1)) / Double(max(count, 1)), 112)
    }

    // MARK: Parts

    private var header: some View
    {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(draft.check?.title ?? "Looking at the files…").font(.title2.weight(.semibold))
                Text(draft.check?.summary ?? " ").foregroundStyle(.secondary)
            }
            let samples = draft.check?.samples ?? []
            HStack(spacing: 6) {
                ForEach(samples) { photo in
                    Thumbnail(photo: photo, status: .waiting, isSelected: false).frame(width: Self.thumbnailWidth(samples.count))
                }
            }
            .frame(height: 64, alignment: .leading)
        }
    }

    private var notes: some View
    {
        VStack(alignment: .leading, spacing: 9) {
            ForEach(draft.notes, id: \.self) { note in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Image(systemName: note.symbol).foregroundStyle(note.color).frame(width: 18)
                    Text(note.text).fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .font(.callout)
    }

    @ViewBuilder private var options: some View
    {
        if let check = draft.check, !check.isEmpty
        {
            Divider()
            if let known = check.known
            {
                MenuSetting(
                    "Cameras", $draft.usesCameras, [true, false],
                    draft.usesCameras
                        ? "Where the pictures were taken comes from “\(known.name)”."
                        : "Works out where the pictures were taken from the pictures alone.",
                    "Another tool, or Gossamer before, worked out these cameras. Using them saves time, and the splat then fits what else was made with them. Gossamer checks some of them against the pictures."
                ) { $0 ? "From \(known.tool)" : "Find Again" }
            }
            if draft.kind == .moving
            {
                MenuSetting(
                    "Line Up By", $draft.startedTogether, [false, true],
                    draft.startedTogether ? "Takes the first frames of all movies as the same moment." : "Compares their sound, or their timecode.",
                    "Gossamer has to know which frames show the same moment. Choose First Frames if the cameras were started together, but have no sound or timecode to tell. One frame off is enough to blur what moves fast."
                ) { $0 ? "First Frames" : "Sound or Timecode" }
            }
            else
            {
                ImportOptions(lens: $draft.lens, frames: $draft.frames, hasMovies: !check.movies.isEmpty)
            }
        }
    }

    @ViewBuilder private var footer: some View
    {
        if session.isReading
        {
            ReadingBar(session: session).frame(maxWidth: .infinity, alignment: .trailing)
        }
        else
        {
            HStack {
                Button("Add…", systemImage: "plus") { session.choosePhotos() }
                Spacer()
                Button("Cancel") { session.cancelImport() }.keyboardShortcut(.cancelAction)
                Button("Continue") { session.continueImport() }.keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent).tint(.blue)
                    .disabled(!draft.canContinue)
            }
            .controlSize(.large)
        }
    }
}
