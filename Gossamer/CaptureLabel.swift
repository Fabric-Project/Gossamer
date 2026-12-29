import GossamerCore
import SwiftUI

/// Says that Gossamer Capture made a movie, and what is in it.
struct CaptureLabel: View
{
    let file: CaptureFile
    static let symbol = "iphone.gen3"

    var body: some View
    {
        Label("Gossamer Capture" + (file.contents.isEmpty ? "" : ": \(file.contents)"), systemImage: Self.symbol)
            .help(
                "Filmed with \(file.info.phoneName) (\(file.info.model)). Its motion helps to place the cameras, and LiDAR's depth helps the splat."
            )
    }
}
