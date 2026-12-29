import GossamerCapture
import GossamerCore
import SwiftUI

/// What the main camera records, and with whom.
struct StatusPanel: View
{
    let lens: CaptureInfo.Lens?
    /// What this phone lacks
    let notes: [String]
    let session: SessionSummary?
    let phones: [(id: String, status: RigStatus)]

    var body: some View
    {
        VStack(alignment: .leading, spacing: 4) {
            if let lens
            {
                Text("\(lens.name.title) \(String(lens.width)) × \(String(lens.height))")
            }
            ForEach(notes, id: \.self) { Text($0) }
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

    @ViewBuilder private func together(_ session: SessionSummary) -> some View
    {
        Text(session.title).font(.callout.bold())
        if let hint = session.hint
        {
            Text(hint).foregroundStyle(.secondary)
        }
        ForEach(phones, id: \.id) { PhoneRow(status: $0.status) }
    }
}
