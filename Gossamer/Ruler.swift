import GossamerCore
import SwiftUI

/// The movies' timecode, or without that the seconds since the last movie starts
struct Ruler: View
{
    let first: Double, scale: Double
    /// In points
    let visible: ClosedRange<Double>
    let timecode: MovieTimecode?

    var body: some View
    {
        Canvas { context, size in
            for mark in marks
            {
                let x = (mark.moment - first) * scale + 4
                guard mark.moment >= first - 1e-6, x <= size.width else
                {
                    continue
                }
                context.fill(Path(CGRect(x: x, y: size.height - 7, width: 1, height: 7)), with: .color(.secondary))
                context.draw(
                    Text(mark.text).font(.caption2).monospacedDigit().foregroundStyle(.secondary), at: CGPoint(x: x + 3, y: size.height - 14),
                    anchor: .leading)
            }
        }
        .allowsHitTesting(false)
    }

    private var marks: [Mark]
    {
        // With room for texts that begin outside
        let moments = (visible.lowerBound - 80) / scale + first...(visible.upperBound + 80) / scale + first
        if let timecode
        {
            return Mark.all(in: moments, apart: 92 / scale, of: timecode)
        }
        return Mark.all(in: moments, apart: 64 / scale)
    }
}
