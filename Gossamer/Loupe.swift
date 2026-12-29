import AVFoundation
import GossamerCore
import SwiftUI

/// The frame at the pointer, large and next to it, as in a loupe.
struct Loupe: View
{
    let skimmer: Skimmer, frames: [MovieFrames]
    let width: Double
    let timecode: MovieTimecode?

    var body: some View
    {
        if let place = skimmer.place, frames.indices.contains(place.row), let image = frames[place.row].current
        {
            let side = min(400, width * 0.6)
            let shape = Double(image.width) / Double(image.height)
            let size = CGSize(width: min(side, side * 0.75 * shape), height: min(side / shape, side * 0.75))
            Image(decorative: image, scale: 1).resizable().frame(width: size.width, height: size.height)
                .overlay(alignment: .bottomTrailing) {
                    Text(timecode?.text(at: place.moment) ?? String(format: "%.2f s", place.moment)).font(.caption).monospacedDigit().padding(.horizontal, 6).padding(
                        .vertical, 2
                    ).background(.regularMaterial, in: Capsule()).padding(6)
                }
                .clipShape(RoundedRectangle(cornerRadius: 8)).overlay {
                    RoundedRectangle(cornerRadius: 8).strokeBorder(.white.opacity(0.35))
                }.shadow(radius: 10)
                .offset(x: min(max(place.x - size.width / 2, 8), max(width - size.width - 8, 8)), y: -8)
                .allowsHitTesting(false).accessibilityHidden(true)
        }
    }
}
