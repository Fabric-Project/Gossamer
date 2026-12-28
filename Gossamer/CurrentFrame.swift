import AVFoundation
import GossamerCore
import SwiftUI

struct CurrentFrame: View
{
    let frames: MovieFrames

    var body: some View
    {
        Color.black.overlay { if let image = frames.current { Image(decorative: image, scale: 1).resizable().scaledToFill() } }
    }
}
