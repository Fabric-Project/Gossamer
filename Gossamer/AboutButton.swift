import SwiftUI

/// Opens the About window from the menu.
struct AboutButton: View
{
    @Environment(\.openWindow) private var openWindow

    var body: some View { Button("About Gossamer") { openWindow(id: About.id) } }
}
