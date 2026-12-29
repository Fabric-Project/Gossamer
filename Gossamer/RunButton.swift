import SwiftUI

/// Starts, pauses and goes on, in the toolbar and the menu
struct RunButton: View
{
    let session: Session

    var body: some View
    {
        let action = session.runAction
        Button(action.title, systemImage: action.symbol) { session.run() }.disabled(!session.canRun).help(action.title + " (⌘R)")
    }
}
