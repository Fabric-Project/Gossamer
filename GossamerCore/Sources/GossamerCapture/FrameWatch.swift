import Foundation
import os

/// Counts frames that come late or not at all, and tells once a second. Outside of debug builds only if some were lost.
struct FrameWatch
{
    private var last: [Int: Double] = [:], counts: [Int: Int] = [:], longest: [Int: Double] = [:], lags: [Int: Double] = [:],
        dropped: [String: Int] = [:], began = 0.0

    mutating func saw(_ source: Int, at time: Double, now: Double)
    {
        if let before = last[source]
        {
            longest[source] = max(longest[source] ?? 0, time - before)
        }
        lags[source] = max(lags[source] ?? 0, now - time)
        last[source] = time
        counts[source] = (counts[source] ?? 0) + 1
        if began == 0
        {
            began = now
        }
        guard now - began >= 1 else
        {
            return
        }
        #if DEBUG
            CaptureLog.note(
                "frames: "
                    + counts.keys.sorted().map {
                        String(
                            format: "%d: %d, longest gap %.0f ms, latest %.0f ms", $0, counts[$0]!, (longest[$0] ?? 0) * 1000,
                            (lags[$0] ?? 0) * 1000)
                    }.joined(separator: "; ")
                    + (dropped.isEmpty ? "" : ", dropped \(dropped)"))
        #else
            if !dropped.isEmpty
            {
                CaptureLog.note("dropped \(dropped)")
            }
        #endif
        counts = [:]
        longest = [:]
        lags = [:]
        dropped = [:]
        began = now
    }
    mutating func missed(_ reason: String)
    {
        dropped[reason, default: 0] += 1
    }
}
