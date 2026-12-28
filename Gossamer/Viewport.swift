import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

/// What the 3D view shows and from where, shared between the window and the engine.
///
/// While cameras are being found it draws them on a queue of its own. Once there is a splat, the engine draws that, and the
/// cameras go on top.
final class Viewport: @unchecked Sendable {
    /// The window sizes the layer, the engine draws into it. Core Animation allows both from any thread.
    struct Surface: @unchecked Sendable { let layer: CAMetalLayer }

    private struct Flight { var from: Orbit, to: Orbit, start: CFTimeInterval }

    /// A moving splat that plays in a loop, or stands still at a moment.
    private struct Playback {
        var length: Double, moment = 0.0
        /// When it began to play from `moment`. Nil while it stands still.
        var began: CFTimeInterval?
        /// Whether every new image asks for the next one. Training draws by itself, and has better things to do.
        var isSmooth = false

        var now: Double { began.map { (moment + CACurrentMediaTime() - $0).truncatingRemainder(dividingBy: length) } ?? moment }
    }

    private struct State: @unchecked Sendable {
        var playback: Playback?
        var orbit: Orbit?
        var flight: Flight?
        var layer: CAMetalLayer?
        var isVisible = false
        /// Asks the engine to draw. Nil until there is a splat.
        var redraw: (@Sendable () -> Void)?
        var scene: PreviewScene?
        /// What the phone recorded. What LiDAR saw is shown until there is a splat.
        var recorded: PreviewScene?
        var isNewScene = false
        /// Whether someone chose the viewpoint, which then stays.
        var isTouched = false
        var showsCameras = true
        var selected: Int?
        /// Photos to draw in another color than the rest.
        var doubtful: Set<Int> = []
    }

    private let state = Mutex(State())
    /// Held while drawing, which happens on two queues.
    private let drawing = NSLock()
    private var renderer: SceneRenderer?
    private let queue = DispatchQueue(label: "local.gossamer.viewport", qos: .userInteractive)
    let needsDrawing = Atomic(false)

    // MARK: What to show

    func show(_ scene: PreviewScene) {
        let recorded = state.withLock { $0.recorded }, scene = recorded.map(scene.adding) ?? scene
        state.withLock {
            ($0.scene, $0.isNewScene) = (scene, true)
            if !$0.isTouched, let overview = Orbit(over: scene.shots.map(\.camera)) { Self.move(&$0, to: overview) }
        }
        invalidate()
    }

    func showRecorded(_ scene: PreviewScene) {
        show(scene)
        state.withLock { $0.recorded = scene }
    }

    func showSplat(from orbit: Orbit, redraw: @escaping @Sendable () -> Void) {
        state.withLock {
            $0.redraw = redraw
            if !$0.isTouched { Self.move(&$0, to: orbit) }
        }
        invalidate()
    }

    /// Forgets the splat and its cameras. `keepsRecorded` goes back to what the phone recorded, seen from the same place.
    func clear(keepsRecorded: Bool = false) {
        state.withLock {
            if keepsRecorded, let recorded = $0.recorded {
                ($0.redraw, $0.selected, $0.doubtful, $0.playback, $0.scene, $0.isNewScene) = (nil, nil, [], nil, recorded, true)
                return
            }
            $0.recorded = nil
            ($0.orbit, $0.flight, $0.redraw, $0.isTouched, $0.selected, $0.doubtful, $0.playback) = (nil, nil, nil, false, nil, [], nil)
            ($0.scene, $0.isNewScene) = (PreviewScene(shots: [], points: []), true)
        }
        invalidate()
    }

    /// The splat moves, for `seconds`. Starts playing.
    func setLength(_ seconds: Double) { state.withLock { $0.playback = Playback(length: seconds, began: CACurrentMediaTime()) }; invalidate() }

    /// Training is over, and all time is for drawing.
    func playSmoothly() { state.withLock { $0.playback?.isSmooth = true }; invalidate() }

    /// Seconds into the clip
    var moment: Double { state.withLock { $0.playback?.now ?? 0 } }

    func play(_ plays: Bool) {
        state.withLock { state in
            guard var playback = state.playback, plays != (playback.began != nil) else { return }
            (playback.moment, playback.began) = (playback.now, plays ? CACurrentMediaTime() : nil)
            state.playback = playback
        }
        invalidate()
    }

    /// Goes to a moment, and plays on from there if it was playing.
    func seek(_ seconds: Double) {
        state.withLock { state in
            guard var playback = state.playback else { return }
            (playback.moment, playback.began) = (min(max(seconds, 0), playback.length), playback.began.map { _ in CACurrentMediaTime() })
            state.playback = playback
        }
        invalidate()
    }

    func mark(_ doubtful: Set<Int>) { state.withLock { $0.doubtful = doubtful }; invalidate() }
    func showCameras(_ shows: Bool) { state.withLock { $0.showsCameras = shows }; invalidate() }

    /// Looks through the camera of `photo`. Without a camera, only marks it as selected.
    func visit(_ photo: Int?) {
        state.withLock {
            $0.selected = photo
            guard let photo, let camera = $0.scene?.camera(of: photo), let shots = $0.scene?.shots else { return }
            $0.isTouched = true
            Self.move(&$0, to: Orbit(at: camera, among: shots.map(\.camera)))
        }
        invalidate()
    }

    func overview() {
        state.withLock {
            guard let shots = $0.scene?.shots, let overview = Orbit(over: shots.map(\.camera)) else { return }
            $0.isTouched = true
            Self.move(&$0, to: overview)
        }
        invalidate()
    }

    func change(_ body: (inout Orbit) -> Void) {
        state.withLock {
            guard var orbit = Self.now($0) else { return }
            body(&orbit)
            ($0.orbit, $0.flight, $0.isTouched) = (orbit, nil, true)
        }
        invalidate()
    }

    /// The photo whose camera is drawn at `point`, in pixels from the top left.
    func photo(at point: SIMD2<Float>, radius: Float) -> Int? {
        let state = state.withLock { $0 }
        guard state.showsCameras, let orbit = Self.now(state), let size = state.layer?.drawableSize else { return nil }
        return state.scene?.photo(at: point, in: orbit.camera(width: Int(size.width), height: Int(size.height)), within: radius)
    }

    private static let flightTime: CFTimeInterval = 0.6

    private static func now(_ state: State) -> Orbit? {
        guard let flight = state.flight else { return state.orbit }
        let t = Float(min((CACurrentMediaTime() - flight.start) / flightTime, 1))
        return Orbit.between(flight.from, flight.to, t * t * (3 - 2 * t))
    }

    private static func move(_ state: inout State, to target: Orbit) {
        state.flight = now(state).map { Flight(from: $0, to: target, start: CACurrentMediaTime()) }
        state.orbit = target
    }

    // MARK: Drawing

    func attach(_ surface: Surface?) { state.withLock { $0.layer = surface?.layer } }

    func setVisible(_ isVisible: Bool) {
        state.withLock { $0.isVisible = isVisible }
        if isVisible { invalidate() }
    }

    /// Asks for a new image. Several requests before it is drawn count as one.
    func invalidate() {
        guard !needsDrawing.exchange(true, ordering: .relaxed) else { return }
        if let redraw = state.withLock({ $0.redraw }) { redraw() } else { queue.async { [self] in _ = try? draw(nil) } }
    }

    /// Called on the engine's queue with a splat, or on this one's without. False if there was nothing to draw.
    func draw(_ trainer: Trainer?) throws -> Bool {
        // An engine that was stopped may not have noticed yet.
        guard trainer == nil || state.withLock({ $0.redraw != nil }), needsDrawing.exchange(false, ordering: .relaxed) else { return false }
        return try drawing.withLock {
            let (now, orbit) = state.withLock { state in
                defer { state.isNewScene = false }
                return (state, Self.now(state))
            }
            if renderer == nil, let device = MTLCreateSystemDefaultDevice() { renderer = try SceneRenderer(device: device) }
            if now.isNewScene, let scene = now.scene { renderer?.show(scene) }
            // Waiting for a drawable of a hidden window would hold up training.
            guard let renderer, let layer = now.layer, now.isVisible, layer.drawableSize.width >= 16, layer.drawableSize.height >= 16 else { return false }
            return try autoreleasepool {
                guard let drawable = layer.nextDrawable() else { return false }
                let texture = drawable.texture
                var camera = (orbit ?? Self.somewhere).camera(width: texture.width, height: texture.height)
                camera.time = Float(now.playback?.now ?? 0)
                if let trainer { try trainer.draw(camera, to: texture) }
                try renderer.draw(camera, to: texture, overlay: trainer != nil, scale: Float(layer.contentsScale), selected: now.selected) { photo in
                    guard now.showsCameras else { return nil }
                    return photo == now.selected ? [0.3, 0.65, 1, 1] : now.doubtful.contains(photo) ? [1, 0.62, 0.04, 0.9] : [0.3, 0.85, 0.4, 0.75]
                }
                drawable.present()
                let isFlying = now.flight.map { CACurrentMediaTime() - $0.start < Self.flightTime + 0.05 } ?? false
                let isPlaying = trainer != nil && now.playback.map { $0.isSmooth && $0.began != nil } ?? false
                if isFlying || isPlaying { invalidate() }
                return true
            }
        }
    }

    /// For an empty view.
    private static let somewhere = Orbit(at: Camera(focal: [1, 1], center: [0.5, 0.5], width: 1, height: 1), among: [Camera(focal: [1, 1], center: [0.5, 0.5], width: 1, height: 1)])
}
