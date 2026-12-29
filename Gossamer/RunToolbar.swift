import SwiftUI

/// The buttons to run it, on the left as in Xcode
struct RunToolbar: ToolbarContent
{
    let session: Session
    var placement = ToolbarItemPlacement.primaryAction

    var body: some ToolbarContent
    {
        // One item, as the toolbar may otherwise move Cancel out of sight. The space keeps it from being hit by mistake.
        ToolbarItem(placement: placement) {
            HStack(spacing: 12) {
                RunButton(session: session)
                CancelButton(session: session)
            }
            .labelStyle(.iconOnly)
        }
    }
}
