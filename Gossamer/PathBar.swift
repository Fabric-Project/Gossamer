import SwiftUI

/// Below the toolbar: where the splat is on its way, and what to see of it
struct PathBar: View
{
    @Bindable var session: Session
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
        .background(Color(nsColor: .controlBackgroundColor).opacity(hasScene ? 0.5 : 1))
    }

    private var viewButtons: some View
    {
        HStack(spacing: 2) {
            Toggle("Cameras", systemImage: session.showsCameras ? "camera.fill" : "camera", isOn: $session.showsCameras)
                .toggleStyle(.button).help("Show or hide the cameras (⌘K)")
            Button("Show Everything", systemImage: "arrow.up.left.and.arrow.down.right") { session.viewport.overview() }
                .help("See all cameras from above (⌘0)")
        }
        .labelStyle(.iconOnly).buttonStyle(.accessoryBar).disabled(!session.hasCameras)
    }
}
