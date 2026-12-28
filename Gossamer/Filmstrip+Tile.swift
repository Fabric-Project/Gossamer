import AVFoundation
import GossamerCore
import SwiftUI

extension Filmstrip
{
    struct Tile: View
    {
        let frames: MovieFrames
        let moment: Double, slack: Double
        @State private var image: CGImage?

        var body: some View
        {
            Color.clear
                .overlay { if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() } }
                .overlay(alignment: .trailing) { Color.black.opacity(0.35).frame(width: 0.5) }
                .task(id: [moment, frames.start]) { // Keeps the old picture until the new one is there
                    if let known = frames.known(moment)
                    {
                        image = known
                        return
                    }
                    try? await Task.sleep(for: .milliseconds(60)) // While zooming or scrolling fast, most aren't needed.
                    guard !Task.isCancelled, let new = await frames.picture(moment, slack: slack), !Task.isCancelled else
                    {
                        return
                    }
                    image = new
                }
        }
    }
}
