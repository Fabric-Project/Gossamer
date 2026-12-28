import GossamerCore
import SwiftUI

@available(iOS 18, *) struct SplatCanvas: UIViewRepresentable
{
    let viewport: Viewport
    /// Someone tapped the camera of a frame, or nothing.
    let tapped: (Int?) -> Void

    func makeUIView(context: Context) -> Canvas
    {
        Canvas(viewport)
    }
    func updateUIView(_ view: Canvas, context: Context)
    {
        view.tapped = tapped
    }
    static func dismantleUIView(_ view: Canvas, coordinator: ())
    {
        view.viewport.setVisible(false)
        view.viewport.attach(nil)
    }
}
