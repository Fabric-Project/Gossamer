import Foundation
import GossamerCore

extension Ruler
{
    /// A line with its time
    struct Mark
    {
        let moment: Double, text: String

        /// Those of whole timecode, at least `apart` seconds from each other
        static func all(in moments: ClosedRange<Double>, apart: Double, of timecode: MovieTimecode) -> [Mark]
        {
            let second = timecode.framesPerSecond
            let steps = [1, 2, 5, 6, 10, 12, 15, 20, 25, 30].filter { second % $0 == 0 && $0 < second } + times.map { $0 * second }
            let step = steps.first { Double($0) >= apart * Double(second) } ?? steps.last!
            let first = timecode.frame(at: moments.lowerBound) / step
            let last = max(timecode.frame(at: moments.upperBound) / step, first)
            return (first...last).map { Mark(moment: timecode.moment(of: $0 * step), text: timecode.text(of: $0 * step)) }
        }

        /// The same for movies without timecode, in seconds since the last one starts
        static func all(in moments: ClosedRange<Double>, apart: Double) -> [Mark]
        {
            let steps = [0.1, 0.2, 0.5] + times.map(Double.init)
            let step = steps.first { $0 >= apart } ?? steps.last!
            let first = Int((moments.lowerBound / step).rounded(.down))
            let last = max(Int((moments.upperBound / step).rounded(.up)), first)
            return (first...last).map { Mark(moment: Double($0) * step, text: text(Double($0) * step, isFine: step < 1)) }
        }

        /// In seconds
        private static let times = [1, 2, 5, 10, 30, 60, 300, 600, 1800, 3600, 7200]

        private static func text(_ moment: Double, isFine: Bool) -> String
        {
            abs(moment) < 60
                ? String(format: isFine ? "%.1f" : "%.0f", moment)
                : String(format: "%d:%02d", Int(moment) / 60, abs(Int(moment)) % 60)
        }
    }
}
