import AVFoundation
import GossamerCore
import SwiftUI

struct FileRow: View
{
    let file: CaptureModel.Saved
    let open: () -> Void
    /// What Gossamer Capture put into it, if it did
    @State private var capture: CaptureFile?

    var body: some View
    {
        HStack(spacing: 12) {
            FilePicture(file: file)
            VStack(alignment: .leading) {
                Text(file.url.deletingPathExtension().lastPathComponent).lineLimit(2)
                Text("\(file.date, format: .dateTime.day().month().hour().minute()) · \(file.bytes, format: .byteCount(style: .file))")
                    .font(.caption).foregroundStyle(.secondary)
                if let capture, !capture.contents.isEmpty
                {
                    Text("\(Image(systemName: CaptureLabel.symbol)) \(capture.contents)").accessibilityLabel(capture.contents).font(
                        .caption
                    ).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if !file.isSplat, CaptureModel.makesSplats
            {
                Button("Splat", action: open).buttonStyle(.bordered).fixedSize().accessibilityLabel("Make Splat")
            }
            ShareLink(item: file.url) { Image(systemName: "square.and.arrow.up") }.buttonStyle(.borderless).accessibilityLabel("Share")
        }
        .task(id: file.url) {
            guard !file.isSplat else
            {
                return
            }
            capture = await withCheckedContinuation { done in
                DispatchQueue.global(qos: .utility).async { [url = file.url] in done.resume(returning: CaptureFile.known(url)) }
            } // Reading blocks
        }
    }
}
