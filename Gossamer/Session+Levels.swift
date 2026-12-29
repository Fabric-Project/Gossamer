import SwiftUI

/// What the bars in the toolbar show
extension Session
{
    /// The loss once there is one, before that which photos have a camera
    var levels: [Level]
    {
        if stage == .media || isOpening
        {
            return []
        }
        if losses.count > 1
        {
            return lossLevels
        }
        // Cameras that led to nothing are no success.
        guard mark(of: .cameras) != .failed, statuses.contains(where: { $0 != .waiting }) else
        {
            return []
        }
        return placementLevels
    }

    /// The first steps are cut off, because they start so high that the rest would look flat.
    private var lossLevels: [Level]
    {
        var sums = [Double](repeating: 0, count: LevelBars.count)
        var counts = [Int](repeating: 0, count: LevelBars.count)
        for (share, loss) in losses
        {
            let bar = min(max(Int(share * Double(LevelBars.count)), 0), LevelBars.count - 1)
            sums[bar] += loss
            counts[bar] += 1
        }
        let means = zip(sums, counts).map { sum, count in count == 0 ? nil : sum / Double(count) }
        let known = means.compactMap { $0 }.sorted()
        let top = max(known[known.count / 2] * 2, .leastNormalMagnitude)
        return means.map { mean in Level(height: mean.map { min($0 / top, 1) }) }
    }

    /// Each bar stands for some of the photos, in their order, and is as high as the share of them that has a camera.
    private var placementLevels: [Level]
    {
        let barCount = min(LevelBars.count, statuses.count)
        return (0..<barCount).map { bar in
            let part = statuses[bar * statuses.count / barCount..<(bar + 1) * statuses.count / barCount]
            guard part.contains(where: { $0 != .waiting }) else
            {
                return Level()
            }
            let placed = part.count { if case .leftOut = $0 { false } else { $0 != .waiting } }
            let isMissing = part.contains { if case .leftOut = $0 { true } else { false } }
            return Level(height: Double(placed) / Double(part.count), color: isMissing ? .orange : .green)
        }
    }
}
