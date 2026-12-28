import SwiftUI

/// Where the phone went during this take, once it knows
struct LiveWay: View
{
    @ObservedObject var live: LiveSight

    var body: some View
    {
        if let pose = live.pose
        {
            WayView(way: live.way, now: pose)
        }
    }
}
