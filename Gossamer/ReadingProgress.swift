import Charts
import GossamerCore
import SwiftUI
import simd

/// Looking through a movie for its best frames.
struct ReadingProgress: View
{
    let session: Session

    var body: some View
    {
        VStack(alignment: .leading, spacing: 8) {
            if session.readProgress > 0
            {
                Text("Picking the sharpest frames…").font(.callout).foregroundStyle(.secondary)
                ProgressView(value: session.readProgress).accessibilityLabel("Picking the sharpest frames")
            }
            else
            {
                ProgressView().controlSize(.small)
            }
            Button("Stop") { session.stopReading() }.keyboardShortcut(.cancelAction)
        }
    }
}
