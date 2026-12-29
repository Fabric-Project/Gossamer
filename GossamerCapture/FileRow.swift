import AVFoundation
import GossamerCore
import SwiftUI

struct FileRow: View
{
    let file: CaptureModel.Saved
    /// What Gossamer Capture put into it, if it did
    @State private var capture: CaptureFile?

    var body: some View
    {
        HStack(spacing: 12) {
            FilePicture(file: file)
            VStack(alignment: .leading) {
                Text(file.title).lineLimit(2)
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
            if CaptureModel.makesSplats
            {
                Image(systemName: "chevron.right").font(.footnote.weight(.semibold)).foregroundStyle(.tertiary)
            }
        }
        .foregroundStyle(Color.primary).contentShape(.rect) // Not in the color of buttons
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
