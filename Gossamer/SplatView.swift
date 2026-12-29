import AppKit
import GossamerCore
import SwiftUI

final class SplatView: NSView
{
    private let viewport: Viewport
    private let metal = CAMetalLayer()
    var onSelect: (Int) -> Void = { _ in }
    /// In points, around the part that nothing covers
    var margins = Margins()
    {
        didSet
        {
            if margins != oldValue
            {
                resize()
            }
        }
    }
    private var pressed: NSPoint?

    init(viewport: Viewport)
    {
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
        setAccessibilityLabel("Cameras and splat")
    }

    @available(*, unavailable) required init?(coder: NSCoder)
    {
        fatalError()
    }

    func detach()
    {
        NotificationCenter.default.removeObserver(self)
        viewport.setVisible(false)
        viewport.attach(nil)
    }

    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool
    {
        true
    }

    override func viewDidMoveToWindow()
    {
        super.viewDidMoveToWindow()
        NotificationCenter.default.removeObserver(self)
        guard let window else
        {
            return
        }
        NotificationCenter.default.addObserver(
            self, selector: #selector(updateVisibility), name: NSWindow.didChangeOcclusionStateNotification, object: window)
        resize()
        updateVisibility()
    }

    @objc private func updateVisibility()
    {
        viewport.setVisible(window?.occlusionState.contains(.visible) ?? false)
    }

    override func setFrameSize(_ size: NSSize)
    {
        super.setFrameSize(size)
        resize()
    }
    override func viewDidChangeBackingProperties()
    {
        super.viewDidChangeBackingProperties()
        resize()
    }

    private func resize()
    {
        let scale = window?.backingScaleFactor ?? 2
        metal.contentsScale = scale
        metal.drawableSize = CGSize(width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded())
        viewport.setMargins(margins.scaled(by: scale))
    }

    /// Of the part that nothing covers
    private var openHeight: Double { max(bounds.height - margins.top - margins.bottom, 1) }
    private var aspect: Float { Float(max(bounds.width - margins.left - margins.right, 1) / openHeight) }

    private func share(_ x: CGFloat, _ y: CGFloat) -> SIMD2<Float>
    {
        SIMD2(Float(x), Float(y)) / Float(openHeight)
    }

    override func mouseDown(with event: NSEvent)
    {
        pressed = event.locationInWindow
    }

    override func mouseUp(with event: NSEvent)
    {
        defer { pressed = nil }
        guard pressed != nil else
        {
            return
        }
        let p = convert(event.locationInWindow, from: nil)
        let scale = Float(metal.contentsScale)
        if let photo = viewport.photo(at: SIMD2(Float(p.x), Float(bounds.height - p.y)) * scale, radius: 14 * scale)
        {
            onSelect(photo)
        }
    }

    override func mouseDragged(with event: NSEvent)
    {
        if let start = pressed
        {
            guard hypot(event.locationInWindow.x - start.x, event.locationInWindow.y - start.y) > 3 else
            {
                return
            }
            pressed = nil // Not a click
        }
        let drag = share(event.deltaX, event.deltaY)
        let aspect = aspect
        let pans = event.modifierFlags.contains(.shift)
        viewport.change { if pans { $0.pan(by: drag, aspect: aspect) } else { $0.turn(by: drag) } }
    }

    override func rightMouseDragged(with event: NSEvent)
    {
        let drag = share(event.deltaX, event.deltaY)
        let aspect = aspect
        viewport.change { $0.pan(by: drag, aspect: aspect) }
    }

    override func scrollWheel(with event: NSEvent)
    {
        if event.hasPreciseScrollingDeltas
        {
            let drag = share(event.scrollingDeltaX, event.scrollingDeltaY)
            let aspect = aspect
            viewport.change { $0.pan(by: drag, aspect: aspect) }
        }
        else
        {
            let factor = exp(Float(event.scrollingDeltaY) * 0.05)
            viewport.change { $0.approach(by: factor) }
        }
    }

    override func magnify(with event: NSEvent)
    {
        let factor = Float(max(1 + event.magnification, 0.2))
        viewport.change { $0.approach(by: factor) }
    }
}
