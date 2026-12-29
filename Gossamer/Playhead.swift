import AVFoundation
import GossamerCore
import SwiftUI

/// Where the moving splat is right now
struct Playhead: View
{
    let session: Session
    let height: Double
    let x: (Double) -> Double

    var body: some View
    {
        if session.hasClip
        {
            TimelineView(.animation(minimumInterval: 1 / 30, paused: !session.isPlaying)) { _ in
                Rectangle().fill(.white).frame(width: 2, height: height).shadow(radius: 1).offset(
                    x: x(session.clipStart + session.viewport.moment)
                ).allowsHitTesting(false)
            }
        }
    }
}
