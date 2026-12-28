import AVFoundation
import GossamerCore
import SwiftUI

/// One movie from its start to its end. Only has pictures where it can be seen.
struct Filmstrip: View
{
    let frames: MovieFrames
    let length: Double, start: Double, scale: Double, height: Double
    /// In points from its start
    let visible: ClosedRange<Double>

    var body: some View
    {
        let whole = length * scale
        let tile = height * 16 / 9
        let count = Int((whole / tile).rounded(.up))
        // Pictures are of rounded moments, so that zooming can use many of them again.
        let step = Foundation.pow(2, floor(Foundation.log2(tile / scale)))
        let first = min(max(Int(visible.lowerBound / tile) - 1, 0), count)
        let last = min(max(Int(visible.upperBound / tile) + 2, first), count)
        ZStack(alignment: .topLeading) {
            Color.secondary.opacity(0.15)
            ForEach(first..<last, id: \.self) { k in
                Tile(frames: frames, moment: ((Double(k) * tile / scale) / step).rounded(.down) * step - start, slack: step / 2)
                    .frame(width: tile, height: height).clipped().offset(x: Double(k) * tile)
            }
        }
        .frame(width: whole, height: height, alignment: .topLeading)
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .allowsHitTesting(false)
    }
}
