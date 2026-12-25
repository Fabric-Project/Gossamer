import AppKit
import KataCore
import SwiftUI

/// The splat, live. Drag to turn, drag with the right button or two fingers to move, pinch or use a wheel to zoom.
struct PreviewView: NSViewRepresentable {
    let viewport: Viewport

    func makeNSView(context: Context) -> SplatView { SplatView(viewport: viewport) }
    func updateNSView(_ view: SplatView, context: Context) {}
    static func dismantleNSView(_ view: SplatView, coordinator: ()) { view.detach() }
}

final class SplatView: NSView {
    private let viewport: Viewport
    private let metal = CAMetalLayer()

    init(viewport: Viewport) {
        self.viewport = viewport
        super.init(frame: .zero)
        metal.device = MTLCreateSystemDefaultDevice()
        metal.pixelFormat = .bgra8Unorm
        metal.framebufferOnly = false // The renderer writes from a compute kernel
        metal.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        metal.isOpaque = true
        metal.backgroundColor = .black
        layer = metal
        wantsLayer = true
        viewport.attach(Viewport.Surface(layer: metal))
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Splat preview")
    }

    @available(*, unavailable) required init?(coder: NSCoder) { fatalError() }

    func detach() {
        NotificationCenter.default.removeObserver(self)
        viewport.setVisible(false)
        viewport.attach(nil)
    }

    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        NotificationCenter.default.removeObserver(self)
        guard let window else { return }
        NotificationCenter.default.addObserver(self, selector: #selector(updateVisibility), name: NSWindow.didChangeOcclusionStateNotification, object: window)
        resize()
        updateVisibility()
    }

    @objc private func updateVisibility() { viewport.setVisible(window?.occlusionState.contains(.visible) ?? false) }

    override func setFrameSize(_ size: NSSize) { super.setFrameSize(size); resize() }
    override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); resize() }

    private func resize() {
        let scale = window?.backingScaleFactor ?? 2
        metal.contentsScale = scale
        metal.drawableSize = CGSize(width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded())
        viewport.invalidate()
    }

    private func share(_ x: CGFloat, _ y: CGFloat) -> SIMD2<Float> { SIMD2(Float(x), Float(y)) / Float(max(bounds.height, 1)) }

    override func mouseDragged(with event: NSEvent) {
        let drag = share(event.deltaX, event.deltaY), pans = event.modifierFlags.contains(.shift)
        viewport.change { if pans { $0.pan(by: drag) } else { $0.turn(by: drag) } }
    }

    override func rightMouseDragged(with event: NSEvent) {
        let drag = share(event.deltaX, event.deltaY)
        viewport.change { $0.pan(by: drag) }
    }

    override func scrollWheel(with event: NSEvent) {
        if event.hasPreciseScrollingDeltas {
            let drag = share(event.scrollingDeltaX, event.scrollingDeltaY)
            viewport.change { $0.pan(by: drag) }
        } else {
            let factor = exp(Float(event.scrollingDeltaY) * 0.05)
            viewport.change { $0.approach(by: factor) }
        }
    }

    override func magnify(with event: NSEvent) {
        let factor = Float(max(1 + event.magnification, 0.2))
        viewport.change { $0.approach(by: factor) }
    }
}
