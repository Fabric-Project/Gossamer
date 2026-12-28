import Charts
import GossamerCore
import SwiftUI
import simd

/// The same in one line, for the bar above the photos.
struct ReadingBar: View
{
    let session: Session

    var body: some View
    {
        HStack(spacing: 8) {
            if session.readProgress > 0
            {
                Text("Picking the sharpest frames…").foregroundStyle(.secondary)
                ProgressView(value: session.readProgress).frame(width: 120).accessibilityLabel("Picking the sharpest frames")
            }
            else
            {
                Text("Reading…").foregroundStyle(.secondary)
                ProgressView().controlSize(.small)
            }
            Button("Stop") { session.stopReading() }.controlSize(.small).keyboardShortcut(.cancelAction)
        }
    }
}
