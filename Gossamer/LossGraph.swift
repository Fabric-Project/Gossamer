import Charts
import GossamerCore
import SwiftUI
import simd

/// How the splat got closer to its photos.
struct LossGraph: View
{
    let losses: [(share: Double, loss: Double)]

    /// The first steps start so high that the rest would look flat.
    private var top: Double { (losses.dropFirst(min(5, losses.count - 1)).map(\.loss).max() ?? 1) * 1.15 }

    var body: some View
    {
        if losses.count > 1
        {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Loss").font(.sectionTitle)
                    Spacer()
                    InfoButton(
                        title: "Loss",
                        text:
                            "How far the splat still is from its photos. Lower is better. It jumps up on the way when training turns to larger pictures, which show more detail to learn, or adds and removes splats."
                    )
                }
                Chart(losses, id: \.share) { LineMark(x: .value("Done", $0.share), y: .value("Loss", $0.loss)).foregroundStyle(.blue) }
                    .chartXScale(domain: 0...1).chartXAxis(.hidden).chartYScale(domain: 0...top).chartPlotStyle { $0.clipped() }
                    .chartYAxis { AxisMarks(values: .automatic(desiredCount: 3)) }
                    .frame(height: 90)
                    .accessibilityLabel("Loss while training")
            }
        }
    }
}
