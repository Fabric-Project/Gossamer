import AVFoundation
import GossamerCore
import SwiftUI

/// Seconds since the last movie starts
struct Ruler: View
{
    let first: Double, scale: Double
    let visible: ClosedRange<Double>

    var body: some View
    {
        Canvas { context, size in
            let steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 300, 600, 1800, 3600]
            let step = steps.first { $0 * scale >= 64 } ?? 7200
            var k = Int(((visible.lowerBound - 80) / scale + first) / step) - 1
            while true
            {
                let moment = Double(k) * step
                let x = (moment - first) * scale + 4
                k += 1
                if x > min(visible.upperBound + 80, size.width)
                {
                    break
                }
                guard moment >= first - 1e-6 else
                {
                    continue
                }
                context.fill(Path(CGRect(x: x, y: size.height - 7, width: 1, height: 7)), with: .color(.secondary))
                let text =
                    abs(moment) < 60
                    ? String(format: step < 1 ? "%.1f" : "%.0f", moment)
                    : String(format: "%d:%02d", Int(moment) / 60, abs(Int(moment)) % 60)
                context.draw(
                    Text(text).font(.caption2).monospacedDigit().foregroundStyle(.secondary), at: CGPoint(x: x + 3, y: size.height - 13),
                    anchor: .leading)
            }
        }
        .allowsHitTesting(false)
    }
}
