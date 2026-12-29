import SwiftUI

/// Opens and closes the sidebar on the right, from the right end of the toolbar
struct InspectorToolbar: ToolbarContent
{
    @Binding var isShown: Bool

    var body: some ToolbarContent
    {
        ToolbarItem(placement: .primaryAction) { Spacer() }
        ToolbarItem(placement: .primaryAction) {
            Button(isShown ? "Hide Inspector" : "Show Inspector", systemImage: "sidebar.trailing") { isShown.toggle() }
                .help(isShown ? "Hide the inspector (⌃⌘I)" : "Show the inspector (⌃⌘I)")
        }
    }
}
