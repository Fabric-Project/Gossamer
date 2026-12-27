import GossamerCore
import SwiftUI

/// A splat while it is made, and after. Drag to turn, drag with two fingers to move, pinch to zoom.
struct SplatView: View {
    let model: CaptureModel
    let take: CaptureModel.Saved
    @State private var maker = SplatMaker()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ZStack(alignment: .bottom) {
                SplatCanvas(viewport: maker.viewport).ignoresSafeArea()
                VStack(spacing: 10) {
                    switch maker.step {
                    case .waiting:
                        Text("Making a splat takes a few minutes and warms up this iPhone. Keep Gossamer Capture open.").font(.callout).multilineTextAlignment(.center)
                        Button("Make Splat") { model.pauseCameras(true); maker.start(take.url) }.buttonStyle(.borderedProminent)
                    case .picking(let share): ProgressView("Choosing frames", value: share)
                    case .working(let title, let share, let remaining):
                        ProgressView(value: share) { Text(title) } currentValueLabel: { Text("About \(Duration.seconds(remaining.rounded()), format: .units(width: .wide, maximumUnitCount: 1)) left") }
                    case .done(let splats): Text("\(splats) splats")
                    case .failed(let reason): Text(reason).multilineTextAlignment(.center)
                    }
                }
                .padding()
                .frame(maxWidth: .infinity)
                .background(.black.opacity(0.6), in: .rect(cornerRadius: 16))
                .padding()
            }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                if let url = maker.exported { ToolbarItem(placement: .primaryAction) { ShareLink(item: url) } }
            }
        }
        #if DEBUG // To test on a phone from a Mac
        .task { if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] != nil { model.pauseCameras(true); maker.start(take.url) } }
        #endif
        .onChange(of: maker.exported) { model.refresh() }
        .onDisappear {
            guard maker.step != .waiting else { return }
            maker.stop()
            model.pauseCameras(false)
        }
    }
}

private struct SplatCanvas: UIViewRepresentable {
    let viewport: Viewport

    func makeUIView(context: Context) -> Canvas { Canvas(viewport) }
    func updateUIView(_ view: Canvas, context: Context) {}
    static func dismantleUIView(_ view: Canvas, coordinator: ()) { view.viewport.setVisible(false); view.viewport.attach(nil) }

    final class Canvas: UIView, UIGestureRecognizerDelegate {
        let viewport: Viewport
        private let metal = CAMetalLayer()

        init(_ viewport: Viewport) {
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
            let turn = UIPanGestureRecognizer(target: self, action: #selector(turn)), pan = UIPanGestureRecognizer(target: self, action: #selector(pan))
            (turn.maximumNumberOfTouches, pan.minimumNumberOfTouches) = (1, 2)
            for gesture in [turn, pan, UIPinchGestureRecognizer(target: self, action: #selector(zoom))] { gesture.delegate = self; addGestureRecognizer(gesture) }
            (isAccessibilityElement, accessibilityLabel, accessibilityTraits) = (true, "Cameras and splat", .image)
        }

        @available(*, unavailable) required init?(coder: NSCoder) { fatalError() }

        override func didMoveToWindow() { super.didMoveToWindow(); viewport.setVisible(window != nil) }

        override func layoutSubviews() {
            super.layoutSubviews()
            // Splats are soft, so two pixels per point are as good as three and take half the time.
            let scale = min(traitCollection.displayScale, 2)
            metal.frame = bounds
            metal.contentsScale = scale
            metal.drawableSize = CGSize(width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded())
            viewport.invalidate()
        }

        private func share(_ gesture: UIPanGestureRecognizer) -> SIMD2<Float> {
            defer { gesture.setTranslation(.zero, in: self) }
            let moved = gesture.translation(in: self)
            return SIMD2(Float(moved.x), Float(moved.y)) / Float(max(bounds.height, 1))
        }

        @objc private func turn(_ gesture: UIPanGestureRecognizer) { let drag = share(gesture); viewport.change { $0.turn(by: drag) } }
        @objc private func pan(_ gesture: UIPanGestureRecognizer) {
            let drag = share(gesture), aspect = Float(bounds.width / max(bounds.height, 1))
            viewport.change { $0.pan(by: drag, aspect: aspect) }
        }
        @objc private func zoom(_ gesture: UIPinchGestureRecognizer) {
            let factor = Float(max(gesture.scale, 0.2))
            gesture.scale = 1
            viewport.change { $0.approach(by: factor) }
        }

        func gestureRecognizer(_ gesture: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool { true }
    }
}
