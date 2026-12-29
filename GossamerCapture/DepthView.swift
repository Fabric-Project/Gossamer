import SwiftUI

/// LiDAR's distances, filling a view of their own
struct DepthView: View
{
    @ObservedObject var live: LiveSight

    var body: some View
    {
        if let depth = live.depth
        {
            Image(decorative: depth, scale: 1).resizable().interpolation(.low).scaledToFill()
        }
    }
}
