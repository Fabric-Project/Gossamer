import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

/// Where the phone went so far, seen from above, and where it looks. Red where it can't tell for sure.
struct WayView: View
{
    private let way: [PoseSample], now: PoseSample

    init(way: [PoseSample], now: PoseSample)
    {
        let even = PoseSample.even(way + [now]) // In meters, if LiDAR tells
        self.way = even.dropLast()
        self.now = even.last!
    }

    /// Too few details to go by
    private static func isUnsure(_ pose: PoseSample) -> Bool
    {
        pose.support < 20
    }

    var body: some View
    {
        VStack(spacing: 4) {
            Canvas { context, size in
                let places = way.map(\.place) + [now.place]
                let low = places.reduce(now.place) { simd_min($0, $1) }
                let high = places.reduce(now.place) { simd_max($0, $1) }
                let middle = (low + high) / 2
                let scale = (Float(size.width) - 24) / max(high.x - low.x, high.y - low.y, 0.3 * now.distance)
                func at(_ p: SIMD3<Float>) -> CGPoint
                {
                    CGPoint(x: size.width / 2 + CGFloat((p.x - middle.x) * scale), y: size.height / 2 - CGFloat((p.y - middle.y) * scale))
                }
                for (from, to) in zip(way, way.dropFirst() + [now])
                {
                    context.stroke(
                        Path {
                            $0.move(to: at(from.place))
                            $0.addLine(to: at(to.place))
                        }, with: .color(Self.isUnsure(to) ? .red : .green), lineWidth: 2)
                }
                // What the camera sees, 12 points long
                let back = simd_float3x3(simd_quatf(vector: now.turn)).transpose
                let eye = at(now.place)
                // Pictures are stored on their side, so left and right are along y.
                func side(_ y: Float) -> CGPoint
                {
                    let d = back * SIMD3(0, y, 1)
                    return CGPoint(x: eye.x + CGFloat(d.x) * 14, y: eye.y - CGFloat(d.y) * 14)
                }
                context.fill(
                    Path {
                        $0.move(to: eye)
                        $0.addLine(to: side(-0.5))
                        $0.addLine(to: side(0.5))
                        $0.closeSubpath()
                    }, with: .color(.white.opacity(0.7)))
                context.fill(
                    Path(ellipseIn: CGRect(x: eye.x - 3, y: eye.y - 3, width: 6, height: 6)),
                    with: .color(Self.isUnsure(now) ? .red : .white))
            }
            .frame(width: 96, height: 96)
            Text(Self.isUnsure(now) ? "Lost, go slower" : length).font(.caption2.monospacedDigit()).foregroundStyle(
                Self.isUnsure(now) ? .red : .white)
        }
        .padding(4).background(.black.opacity(0.5), in: .rect(cornerRadius: 10))
        .accessibilityElement().accessibilityLabel("Way of the camera").accessibilityValue(Self.isUnsure(now) ? "Lost, go slower" : length)
    }

    private var length: String
    {
        let length = zip(way, way.dropFirst()).reduce(Float(0)) { $0 + simd_distance($1.0.place, $1.1.place) }
        return now.perMeter > 0 ? String(format: "%.1f m", length) : "Following"
    }
}
