import GossamerCore
import SwiftUI

/// What was chosen on the import screen, with the way back to it.
struct ImportSummary: View
{
    let session: Session

    var body: some View
    {
        if let draft = session.imported, let check = draft.check
        {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 3) {
                    Label(draft.kind.title, systemImage: draft.kind.symbol).font(.headline)
                    Text("From \(check.title)").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Change…") { session.changeImport() }.controlSize(.small).disabled(session.isReading)
                    .help("Choose another kind of splat, lens or number of frames")
            }
        }
    }
}
