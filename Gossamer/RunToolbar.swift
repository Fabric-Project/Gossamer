import SwiftUI

/// The buttons to run it, at the right end of the toolbar
struct RunToolbar: ToolbarContent
{
    let session: Session

    var body: some ToolbarContent
    {
        ToolbarItem(placement: .primaryAction) { Spacer() }
        ToolbarItem(placement: .primaryAction) { RunButton(session: session).labelStyle(.iconOnly) }
        // Keeps Cancel from being hit by mistake.
        ToolbarItem(placement: .primaryAction) { Color.clear.frame(width: 16, height: 1).accessibilityHidden(true) }
        ToolbarItem(placement: .primaryAction) { CancelButton(session: session).labelStyle(.iconOnly) }
    }
}
