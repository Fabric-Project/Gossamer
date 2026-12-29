import GossamerCore
import SwiftUI

@available(iOS 18, *) extension SplatCanvas
{
    final class Canvas: UIView, UIGestureRecognizerDelegate
    {
        let viewport: Viewport
        var tapped: (Int?) -> Void = { _ in }
        private let metal = CAMetalLayer()

        init(_ viewport: Viewport)
        {
            self.viewport = viewport
            super.init(frame: .zero)
            metal.device = MTLCreateSystemDefaultDevice()
            metal.pixelFormat = .bgra8Unorm
            metal.framebufferOnly = false // The renderer writes from a compute kernel
            metal.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
            metal.isOpaque = true
            backgroundColor = .black
            layer.addSublayer(metal)
            viewport.attach(Viewport.Surface(layer: metal))
            let turn = UIPanGestureRecognizer(target: self, action: #selector(turn))
            let pan = UIPanGestureRecognizer(target: self, action: #selector(pan))
            turn.maximumNumberOfTouches = 1
            pan.minimumNumberOfTouches = 2
            for gesture in [
                turn, pan, UITapGestureRecognizer(target: self, action: #selector(tap)),
                UIPinchGestureRecognizer(target: self, action: #selector(zoom))
            ]
            {
                gesture.delegate = self
                addGestureRecognizer(gesture)
            }
            isAccessibilityElement = true
            accessibilityLabel = "Cameras and splat"
            accessibilityTraits = .image
        }

        @available(*, unavailable) required init?(coder: NSCoder)
        {
            fatalError()
        }

        override func didMoveToWindow()
        {
            super.didMoveToWindow()
            viewport.setVisible(window != nil)
        }

        override func layoutSubviews()
        {
            super.layoutSubviews()
            // Splats are soft, so two pixels per point are as good as three and take half the time.
            let scale = min(traitCollection.displayScale, 2)
            metal.frame = bounds
            metal.contentsScale = scale
            metal.drawableSize = CGSize(width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded())
            viewport.invalidate()
        }

        private func share(_ gesture: UIPanGestureRecognizer) -> SIMD2<Float>
        {
            defer { gesture.setTranslation(.zero, in: self) }
            let moved = gesture.translation(in: self)
            return SIMD2(Float(moved.x), Float(moved.y)) / Float(max(bounds.height, 1))
        }

        @objc private func turn(_ gesture: UIPanGestureRecognizer)
        {
            let drag = share(gesture)
            viewport.change { $0.turn(by: drag) }
        }
        @objc private func pan(_ gesture: UIPanGestureRecognizer)
        {
            let drag = share(gesture)
            let aspect = Float(bounds.width / max(bounds.height, 1))
            viewport.change { $0.pan(by: drag, aspect: aspect) }
        }
        @objc private func tap(_ gesture: UITapGestureRecognizer)
        {
            let place = gesture.location(in: self)
            let scale = metal.contentsScale
            tapped(viewport.photo(at: SIMD2(Float(place.x * scale), Float(place.y * scale)), radius: Float(24 * scale)))
        }
        @objc private func zoom(_ gesture: UIPinchGestureRecognizer)
        {
            let factor = Float(max(gesture.scale, 0.2))
            gesture.scale = 1
            viewport.change { $0.approach(by: factor) }
        }

        func gestureRecognizer(_ gesture: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool
        {
            true
        }
    }
}
