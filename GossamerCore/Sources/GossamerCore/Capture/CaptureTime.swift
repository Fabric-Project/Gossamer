import AVFoundation
import CoreGraphics
import GossamerTracking
import Synchronization
import simd

/// How seconds of a movie relate to the clock that all phones share: a straight line through what was measured, the surer the more it counts.
public struct CaptureTime: Sendable
{
    /// Shared nanoseconds at second 0
    public let start: Double
    /// Shared nanoseconds per second of the movie
    public let rate: Double

    init(_ info: CaptureInfo, _ samples: [ClockSample])
    {
        let base = Double(info.start)
        // Numbers relative to the start, for nanoseconds since a phone was switched on are too long to square.
        let points = samples.map {
            (x: $0.time, y: Double($0.shared - info.start) - $0.time * 1e9, w: 1 / pow(Double(max($0.error, 50_000)), 2))
        }
        let sum = points.reduce(0) { $0 + $1.w }
        let x = points.reduce(0) { $0 + $1.w * $1.x } / max(sum, 1e-300)
        let y = points.reduce(0) { $0 + $1.w * $1.y } / max(sum, 1e-300)
        let spread = points.reduce(0) { $0 + $1.w * ($1.x - x) * ($1.x - x) }
        guard points.count >= 2, let first = points.first, let last = points.last else
        {
            start = base
            rate = 1e9
            return
        }
        // Over less than 20 s, drift is smaller than what is measured wrong. No quartz is off by more than 100 ppm.
        let slope = last.x - first.x > 20 && spread > 0 ? points.reduce(0) { $0 + $1.w * ($1.x - x) * ($1.y - y) } / spread : 0
        let drift = min(max(slope, -1e5), 1e5)
        start = base + y - drift * x
        rate = 1e9 + drift
    }

    public func shared(_ seconds: Double) -> Double
    {
        start + seconds * rate
    }
    /// The second of the movie at a moment of the shared clock
    public func seconds(_ shared: Double) -> Double
    {
        (shared - start) / rate
    }
}
