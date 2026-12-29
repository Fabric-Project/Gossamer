import GossamerCore
import SwiftUI
import simd

/// Plays a moving splat, and shows where in it the view is.
struct Player: View
{
    @Bindable var session: Session

    var body: some View
    {
        let length = session.playLength
        TimelineView(.animation(minimumInterval: 1 / 30, paused: !session.isPlaying)) { _ in
            let moment = session.viewport.moment
            HStack(spacing: 10) {
                Button(session.isPlaying ? "Pause" : "Play", systemImage: session.isPlaying ? "pause.fill" : "play.fill") {
                    session.isPlaying.toggle()
                }
                .labelStyle(.iconOnly).buttonStyle(.borderless).frame(width: 18).help("Play or pause (Space)")
                Scrubber(length: length, viewport: session.viewport, moment: moment)
                Text(String(format: "%.1f of %.1f s", moment, length)).font(.callout).monospacedDigit().foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 7).frame(maxWidth: 460).background(
            .regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}
