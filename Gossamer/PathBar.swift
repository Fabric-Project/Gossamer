import SwiftUI

/// Below the toolbar: where the splat is on its way, and what to see of it
struct PathBar: View
{
    let session: Session
    /// Whether there is a view of the scene below
    var hasScene = true

    var body: some View
    {
        VStack(spacing: 0) {
            content
            Divider()
        }
    }

    private var content: some View
    {
        HStack(spacing: 4) {
            ViewThatFits(in: .horizontal) {
                StageTrail(session: session, isNarrow: false)
                StageTrail(session: session, isNarrow: true)
            }
            Spacer(minLength: 8)
            if hasScene
            {
                viewButtons
            }
        }
        .padding(.horizontal, 8).frame(height: 28)
        .background(Color(nsColor: .controlBackgroundColor))
    }

    private var viewButtons: some View
    {
        HStack(spacing: 2) {
            viewButton("Cameras", session.showsCameras ? "camera.fill" : "camera") { session.showsCameras.toggle() }
                .accessibilityAddTraits(session.showsCameras ? [.isToggle, .isSelected] : .isToggle).help("Show or hide the cameras (⌘K)")
            viewButton("Show Everything", "arrow.up.left.and.arrow.down.right") { session.viewport.overview() }
                .help("See all cameras from above (⌘0)")
        }
        .disabled(!session.hasCameras)
    }

    /// Not in the style `accessoryBar`: in here, only a line 2 points high of such a button takes clicks.
    private func viewButton(_ title: String, _ symbol: String, _ action: @escaping () -> Void) -> some View
    {
        Button(action: action) {
            Label(title, systemImage: symbol).labelStyle(.iconOnly).frame(width: 28, height: 24).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}
