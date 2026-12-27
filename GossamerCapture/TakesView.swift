import AVFoundation
import GossamerCore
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

    private func row(_ file: CaptureModel.Saved) -> some View { FileRow(file: file, open: { opened = file }).swipeActions { Button("Delete", role: .destructive) { doomed = file } } }
}

private struct FileRow: View {
    let file: CaptureModel.Saved
    let open: () -> Void
    /// What Gossamer Capture put into it, if it did
    @State private var capture: CaptureFile?

    var body: some View {
        HStack(spacing: 12) {
            FilePicture(file: file)
            VStack(alignment: .leading) {
                Text(file.date, format: .dateTime.day().month().hour().minute().second())
                Text(file.bytes, format: .byteCount(style: .file)).font(.caption).foregroundStyle(.secondary)
                if let capture, !capture.contents.isEmpty { Text("\(Image(systemName: CaptureLabel.symbol)) \(capture.contents)").accessibilityLabel(capture.contents).font(.caption).foregroundStyle(.secondary) }
            }
            Spacer()
            if !file.isSplat { Button("Splat", action: open).buttonStyle(.bordered).fixedSize().accessibilityLabel("Make Splat") }
            ShareLink(item: file.url) { Image(systemName: "square.and.arrow.up") }.buttonStyle(.borderless).accessibilityLabel("Share")
        }
        .task(id: file.url) {
            guard !file.isSplat else { return }
            capture = await withCheckedContinuation { done in DispatchQueue.global(qos: .utility).async { [url = file.url] in done.resume(returning: CaptureFile.known(url)) } } // Reading blocks
        }
    }
}

/// A frame of a movie, or what a splat looks like
private struct FilePicture: View {
    let file: CaptureModel.Saved
    @State private var image: CGImage?

    var body: some View {
        Color.secondary.opacity(0.15)
            .overlay {
                if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() }
                else { Image(systemName: file.isSplat ? "cube.transparent" : "film").foregroundStyle(.secondary) }
            }
            .frame(width: 64, height: 64).clipShape(.rect(cornerRadius: 8)).accessibilityHidden(true)
            .task(id: file.url) { image = await SmallPictures.picture(of: file.url, "list") { await Self.read(file) } }
    }

    private static func read(_ file: CaptureModel.Saved) async -> CGImage? {
        guard file.isSplat else { return await frame(of: file.url) }
        if let picture = UIImage(contentsOfFile: CaptureModel.picture(of: file.url).path)?.cgImage { return picture }
        return await frame(of: file.url.deletingPathExtension().appendingPathExtension("mov")) // Splats of older versions have no picture.
    }

    /// From the middle, as takes often start and end with a look at the floor
    private static func frame(of movie: URL) async -> CGImage? {
        let asset = AVURLAsset(url: movie), generator = AVAssetImageGenerator(asset: asset)
        (generator.appliesPreferredTrackTransform, generator.maximumSize) = (true, CGSize(width: 256, height: 256))
        guard let length = try? await asset.load(.duration) else { return nil }
        return try? await generator.image(at: CMTimeMultiplyByFloat64(length, multiplier: 0.5)).image
    }
}
