import SwiftUI

/// Where the splat is on its way, what goes on, and the buttons to run it
struct MainToolbar: ToolbarContent
{
    let session: Session
    let isNarrow: Bool

    var body: some ToolbarContent
    {
        ToolbarItem(placement: .navigation) { StageTrail(session: session, isNarrow: isNarrow) }
        ToolbarItem(placement: .principal) { StatusDisplay(session: session, isNarrow: isNarrow) }
        ToolbarItem(placement: .primaryAction) {
            RunButton(session: session).labelStyle(.titleAndIcon)
        }
        // Keeps Cancel from being hit by mistake.
        ToolbarItem(placement: .primaryAction) { Color.clear.frame(width: 16, height: 1).accessibilityHidden(true) }
        // Always there, so that the other button doesn't move away under the pointer.
        ToolbarItem(placement: .primaryAction) { CancelButton(session: session).labelStyle(.iconOnly) }
    }
}
