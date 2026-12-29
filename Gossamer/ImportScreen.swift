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
                VStack(alignment: .leading, spacing: 30) {
                    ImportSection(title: "What to Make", isBoxed: false) { kinds }
                    ImportSection(title: "Your Media") { media }
                    if draft.check?.isEmpty == false
                    {
                        ImportSection(title: "How to Read It") { options.disabled(session.isReading) }
                    }
                    if !draft.notes.isEmpty
                    {
                        ImportSection(title: "Good to Know", isBoxed: false) { notes }
                    }
                }
                .frame(width: Self.width)
                .onGeometryChange(for: Double.self) {
                    $0.size.height
                } action: {
                    contentHeight = $0
                }
            }
            .scrollBounceBehavior(.basedOnSize).frame(width: Self.width).frame(maxHeight: contentHeight)
            VStack(spacing: 16) {
                Divider()
                footer
            }
            .frame(width: Self.width)
        }
        .padding(.vertical, 24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private static let thumbnailHeight = 64.0

    /// All of them fit in one row, and leave no gaps if they are upright.
    private static func thumbnailWidth(_ photo: PhotoInfo, among count: Int) -> Double
    {
        let share = (width - 2 * ImportSection<EmptyView>.margin - 6 * Double(count - 1)) / Double(max(count, 1))
        return min(share, 112, thumbnailHeight * Double(photo.width) / Double(max(photo.height, 1)))
    }

    // MARK: Parts

    private var kinds: some View
    {
        HStack(spacing: 12) { ForEach(SplatKind.allCases, id: \.self) { KindCard(draft: draft, kind: $0) } }
            .fixedSize(horizontal: false, vertical: true)
    }

    private var media: some View
    {
        VStack(alignment: .trailing, spacing: 12) {
            header.frame(maxWidth: .infinity, alignment: .leading)
            Button("Add…", systemImage: "plus") { session.choosePhotos() }.help("Add more photos or movies").disabled(session.isReading)
        }
    }

    private var header: some View
    {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(draft.check?.title ?? "Looking at the files…").font(.headline)
                Text(draft.check?.summary ?? " ").font(.callout).foregroundStyle(.secondary)
            }
            let samples = draft.check?.samples ?? []
            HStack(spacing: 6) {
                ForEach(samples) { photo in
                    Thumbnail(photo: photo, status: .waiting, isSelected: false).frame(width: Self.thumbnailWidth(photo, among: samples.count))
                }
            }
            .frame(height: Self.thumbnailHeight, alignment: .leading)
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
        .font(.callout).foregroundStyle(.secondary)
    }

    @ViewBuilder private var options: some View
    {
        if let check = draft.check, !check.isEmpty
        {
            if let known = check.known
            {
                MenuSetting(
                    "Cameras", $draft.usesCameras, [true, false],
                    draft.usesCameras
                        ? "Where the pictures were taken comes from “\(known.name)”."
                        : "Works out where the pictures were taken from the pictures alone.",
                    "Another tool, or Gossamer before, worked out these cameras. Using them saves time, and the splat then fits what else was made with them. Gossamer checks some of them against the pictures."
                ) { $0 ? "From \(known.tool)" : "Find Again" }
                Divider()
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

    private var footer: some View
    {
        HStack {
            Spacer()
            Button("Cancel") { cancel() }.keyboardShortcut(.cancelAction)
            Button("Continue") { session.continueImport() }.keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent).tint(.blue)
                .disabled(!draft.canContinue || session.isReading)
        }
        .controlSize(.large)
    }

    /// First only stops reading, if it does that.
    private func cancel()
    {
        if session.isReading
        {
            session.stopReading()
        }
        else
        {
            session.cancelImport()
        }
    }
}
