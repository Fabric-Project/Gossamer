import SwiftUI

/// Bars side by side, like those of an equalizer. Those not known yet are dots.
struct LevelBars: View
{
    static let count = 32
    let levels: [Level]

    var body: some View
    {
        Canvas { context, size in
            let step = min(size.width / Double(max(levels.count, 1)), 8)
            let start = size.width - step * Double(levels.count)
            for (index, level) in levels.enumerated()
            {
                let height = max((level.height ?? 0) * size.height, 2)
                let bar = CGRect(x: start + Double(index) * step, y: size.height - height, width: max(step - 1, 1), height: height)
                let color = level.height == nil ? Color.secondary.opacity(0.35) : level.color
                context.fill(Path(roundedRect: bar, cornerRadius: 0.5), with: .color(color))
            }
        }
    }
}
