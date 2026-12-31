import GossamerCapture
import GossamerCore
import SwiftUI

/// What the main camera records, and with whom.
struct StatusPanel: View
{
    let lens: CaptureInfo.Lens?
    let frameRate: Int?
    /// What this phone lacks
    let notes: [String]
    let session: SessionSummary?
    let mac: String?
    let phones: [(id: String, status: RigStatus)]
    let aim: Aim?

    var body: some View
    {
        VStack(alignment: .leading, spacing: 4) {
            if let lens
            {
                camera(lens)
            }
            ForEach(notes, id: \.self) { Text($0) }
            if let mac { Label(mac, systemImage: "desktopcomputer").lineLimit(1) }
            if let session
            {
                Divider().overlay(.white.opacity(0.4))
                together(session)
            }
        }
        .font(.caption.monospacedDigit())
        .multilineTextAlignment(.leading)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: 200, alignment: .leading)
        .fixedSize(horizontal: true, vertical: false)
        .padding(8)
        .background(.black.opacity(0.5), in: .rect(cornerRadius: 8))
    }

    private func camera(_ lens: CaptureInfo.Lens) -> some View
    {
        VStack(alignment: .leading, spacing: 0) {
            Text(lens.name.title).bold()
            Text("\(String(lens.width))×\(String(lens.height))")
            if let frameRate
            {
                Text("\(frameRate) Hz")
            }
        }
        .font(.caption.monospaced())
    }

    @ViewBuilder private func together(_ session: SessionSummary) -> some View
    {
        Text(session.title).font(.callout.bold())
        if let hint = session.hint
        {
            Text(hint).foregroundStyle(.secondary)
        }
        ForEach(phones, id: \.id) { PhoneRow(status: $0.status, aim: aim) }
    }
}
