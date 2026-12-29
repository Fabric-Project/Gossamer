import SwiftUI

/// What goes on, in the middle of the toolbar
struct StatusToolbar: ToolbarContent
{
    let session: Session
    /// Width of what the display is centered above
    let room: Double

    var body: some ToolbarContent
    {
        ToolbarItem(placement: .principal) { StatusDisplay(session: session, width: min(max(room - 40, 220), 520)) }
    }
}
