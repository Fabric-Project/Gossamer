import SwiftUI

/// LiDAR's distances, as large as the camera's picture behind them, which has the same shape
struct DepthOverlay: View
{
    @ObservedObject var live: LiveSight

    var body: some View
    {
        if let depth = live.depth
        {
            GeometryReader { place in
                Image(decorative: depth, scale: 1).resizable().interpolation(.low).scaledToFill().frame(
                    width: place.size.width, height: place.size.height
                ).clipped()
            }
            .opacity(0.65).ignoresSafeArea().allowsHitTesting(false).accessibilityHidden(true)
        }
    }
}
