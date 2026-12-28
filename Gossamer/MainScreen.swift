import Charts
import GossamerCore
import SwiftUI
import simd

/// The scene above, its photos below, and what to do on the right.
struct MainScreen: View
{
    let session: Session

    var body: some View
    {
        HStack(spacing: 0) {
            VSplitView {
                SceneArea(session: session).frame(maxWidth: .infinity, minHeight: 200, idealHeight: 560, maxHeight: .infinity)
                PhotoArea(session: session).frame(maxWidth: .infinity, minHeight: 150, idealHeight: 270, maxHeight: .infinity)
            }
            Divider()
            Sidebar(session: session).frame(width: 270)
        }
    }
}
