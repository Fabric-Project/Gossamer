import AppKit
import GossamerCore
import SwiftUI

/// The cameras and the splat, live. Click a camera to select its photo, drag to turn, drag with the right button or two fingers to move, pinch or use a wheel to zoom.
struct PreviewView: NSViewRepresentable
{
    let viewport: Viewport
    var margins = Margins()
    let onSelect: (Int) -> Void

    func makeNSView(context: Context) -> SplatView
    {
        SplatView(viewport: viewport)
    }
    func updateNSView(_ view: SplatView, context: Context)
    {
        view.onSelect = onSelect
        view.margins = margins
    }
    static func dismantleNSView(_ view: SplatView, coordinator: ())
    {
        view.detach()
    }
}
