import GossamerCore
import SwiftUI

/// Chooses what a splat is made of and with, then shows it while it is made, and after. Drag to turn, drag with two fingers to
/// move, pinch to zoom.
struct SplatView: View, SettingControls {
    @Bindable var model: CaptureModel
    let take: CaptureModel.Saved
    @State private var maker = SplatMaker()
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase

    /// Whether there is nothing to see in 3D yet
    private var isChoosing: Bool { switch maker.step { case .picking, .choosing: true; default: false } }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                SplatCanvas(viewport: maker.viewport) { maker.select($0) }
                    .overlay(alignment: .top) { if let i = maker.selection, maker.photos.indices.contains(i) { FrameCard(maker: maker, index: i).padding(10) } }
                    .frame(height: !isChoosing ? nil : maker.isRecorded ? 220 : 0) // What the phone recorded, above the settings
                if isChoosing { settings }
                Divider()
                FrameStrip(maker: maker)
                bottom.padding(.horizontal).padding(.bottom, 8)
            }
            .navigationTitle(isChoosing ? "New Splat" : "Splat").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                ToolbarItemGroup(placement: .primaryAction) {
                    if !isChoosing { Toggle("Cameras", systemImage: "camera", isOn: $maker.showsCameras) }
                    if let url = maker.exported { ShareLink(item: url) }
                }
            }
        }
        .task {
            model.pauseCameras(true)
            maker.pick(take.url, frames: model.splatOptions.frames)
        }
        #if DEBUG // To test on a phone from a Mac: "1", or "full" for the largest settings
        .task { if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] == "full" { (model.splatOptions.preset, model.splatOptions.frames) = (.full, 120) } }
        .onChange(of: maker.step) { if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] != nil, maker.step == .choosing { maker.make(take.url, model.splatOptions) } }
        #endif
        .onChange(of: model.splatOptions.frames) { maker.pick(take.url, frames: model.splatOptions.frames) }
        .onChange(of: maker.exported) { model.refresh() }
        .onChange(of: phase) { maker.pause(phase != .active) }
        .onDisappear {
            maker.stop()
            model.pauseCameras(false)
        }
    }

    // MARK: Settings

    private var settings: some View {
        let options = model.splatOptions, count = maker.photos.isEmpty ? options.frames : maker.photos.count
        let least = max(1000 / Double(count), 1), most = min(10_000 / Double(count), TrainingOptions.mostStepsPerPhoto), steps = options.steps(photos: count)
        return ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                choice("Preset", $model.splatOptions.preset, SplatOptions.Preset.allCases, options.preset == nil ? "Your own mix of settings." : "Sets image size, matches, retries and steps.",
                       "Fast is for a quick look. Balanced suits most takes. Full takes the longest, the most memory, and warms up this iPhone the most.") { $0.rawValue }
                Divider()
                choice("Frames", $model.splatOptions.frames, SplatOptions.allFrames, "Aims for \(options.frames) sharp frames of the movie.",
                       "How many frames to take of the movie, the sharpest ones, evenly along the camera's way. More can fill gaps, but finding the cameras takes longer.") { "\($0)" }
                choice("Image Size", $model.splatOptions.longestSide, SplatOptions.allSides, "Up to \(options.longestSide) pixels.",
                       "How large the pictures are that the splat learns from. Larger ones show finer detail, but take longer and need more memory. Finding the cameras does not depend on it.") { "\($0)" }
                if model.cameras?.depth != nil {
                    choice("LiDAR Depth", $model.splatOptions.usesLidar, [true, false], options.usesLidar ? "Adds points to start from, and keeps splats on surfaces." : "Goes by the pictures alone.",
                           "LiDAR measured how far things are. That helps with plain walls and few pictures. Turn it off if surfaces come out in the wrong place, as with glass and mirrors.") { $0 ? "On" : "Off" }
                }
                choice("Pose Match Count", $model.splatOptions.matches, MatchCount.allCases, options.matches.note,
                       "To find where each picture was taken, Gossamer looks for the same details in several of them. This is how many it compares. More can help if pictures overlap little.") { $0.title }
                choice("Pose Retry", $model.splatOptions.retries, [0, 1, 2], options.retries == 0 ? "Pictures that don't fit at first are left out." : "Tries again to place pictures that don't fit at first.",
                       "Some pictures can't be tied to the rest at first. This is how often Gossamer tries again once it knows more. It takes no time if all of them fit.") { "\($0)" }
                amount("Training Steps", $model.splatOptions.stepsPerPhoto, most < 1.05 * least ? nil : least...most, usual: TrainingOptions.usualStepsPerPhoto, "\(steps.formatted()) steps for \(count) frames. Sees each about \(Int(TrainingOptions.looks(steps: steps, photos: count).rounded())) times.",
                       "How long the splat learns from the pictures. More brings out detail, but the time grows with it. With few pictures, more makes other views worse, so the slider stops before that.")
                choice("Color Detail (SH)", $model.splatOptions.degree, [0, 1, 2, 3], degreeNote(options.degree),
                       "How much a color may change with the direction you look from, as on shiny things. This is the degree of the spherical harmonics. Lower ones make smaller files.") { "\($0)" }
                amount("Splat Density", $model.splatOptions.density, 0...1, usual: 0.5, densityNote(options.density) + " At most 500,000 on an iPhone.",
                       "How many splats to make, compared with what the scene asks for. That is known once part of the training is done. Fewer go where they are needed most, and make a smaller file. More take longer and need more memory, and don't always look better.")
                holdOut($model.splatOptions.holdsOut)
            }
            .padding()
        }
    }

    // MARK: Below

    @ViewBuilder private var bottom: some View {
        VStack(spacing: 8) {
            switch maker.step {
            case .picking(let share): ProgressView("Picking the sharpest frames…", value: share)
            case .choosing:
                wide("Make Splat") { maker.make(take.url, model.splatOptions) }.buttonStyle(.borderedProminent)
                note("Takes a few minutes and warms up this iPhone. Pauses while you use another app.")
            case .working(let title, let share, let remaining):
                ProgressView(value: share) { Text(title) } currentValueLabel: { if remaining > 0 { Text("About \(Duration.seconds(remaining.rounded()), format: .units(width: .wide, maximumUnitCount: 1)) left") } }
                if maker.splatCount > 0 { Text("\(maker.splatCount.formatted()) splats").font(.caption).monospacedDigit().foregroundStyle(.secondary) }
                LossGraph(losses: maker.losses)
                wide("Cancel") { maker.changeSettings() }.buttonStyle(.bordered)
            case .done(let splats, let match, let heldMatch):
                Text("\(splats.formatted()) splats").font(.callout)
                Text(String(format: "Photo match %.1f dB", match) + (heldMatch.map { String(format: ", held-out match %.1f dB", $0) } ?? "")).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                LossGraph(losses: maker.losses)
                wide("Change Settings and Redo") { maker.changeSettings() }.buttonStyle(.bordered).disabled(maker.exported == nil)
            case .failed(let reason):
                Text(reason).font(.callout).multilineTextAlignment(.center)
                if !maker.photos.isEmpty { wide("Change Settings and Redo") { maker.changeSettings() }.buttonStyle(.borderedProminent) }
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View { Button(action: action) { Text(title).frame(maxWidth: .infinity) }.controlSize(.large) }
}

/// All frames in the order they were filmed, marked by what became of them.
private struct FrameStrip: View {
    let maker: SplatMaker
    @State private var showsProblems = false

    var body: some View {
        let problems = maker.problems, shown = showsProblems && !problems.isEmpty ? problems : Array(maker.photos.indices)
        VStack(spacing: 6) {
            HStack {
                if problems.isEmpty { Text("\(maker.photos.count) frames").foregroundStyle(.secondary) } else {
                    Picker("Show", selection: $showsProblems) {
                        Text("All \(maker.photos.count)").tag(false)
                        Text("Needs Attention \(problems.count)").tag(true)
                    }
                    .pickerStyle(.segmented)
                }
                Spacer()
                let used = maker.statuses.count { $0 == .used }
                if used > 0 { Label("\(used) used", systemImage: "checkmark.circle.fill").foregroundStyle(.green) }
                let held = maker.statuses.count { $0 == .heldOut }
                if held > 0 { Label("\(held) held out", systemImage: "eye.slash.circle.fill").foregroundStyle(.blue) }
            }
            .font(.caption).monospacedDigit().padding(.horizontal)
            ScrollViewReader { reader in
                ScrollView(.horizontal) {
                    HStack(spacing: 4) { // Not lazy: each picture is read from the movie, which should happen once
                        ForEach(PhotoTile.all(shown, of: maker.photos), id: \.self) { tile in
                            if maker.photos.indices.contains(tile.photo) { // SwiftUI may still draw frames that are gone.
                                Button { maker.select(maker.selection == tile.photo ? nil : tile.photo) } label: {
                                    Thumbnail(photo: maker.photos[tile.photo], status: maker.status(tile.photo), isSelected: maker.selection == tile.photo, longestSide: 240, isDepth: tile.isDepth)
                                }
                                .buttonStyle(.plain).id(tile)
                            }
                        }
                    }
                    .padding(.horizontal)
                }
                .scrollIndicators(.hidden)
                .onChange(of: maker.selection) { _, i in if let i { withAnimation { reader.scrollTo(PhotoTile(photo: i), anchor: .center) } } }
            }
            .frame(height: 76)
        }
        .padding(.vertical, 8)
    }
}

/// One frame, and why it was left out if it was
private struct FrameCard: View {
    let maker: SplatMaker
    let index: Int

    var body: some View { if maker.photos.indices.contains(index) { card(maker.photos[index], maker.status(index)) } }

    private func card(_ photo: PhotoInfo, _ status: PhotoStatus) -> some View {
        HStack(alignment: .top, spacing: 10) {
            HStack(spacing: 4) {
                Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640)
                if photo.hasDepth { Thumbnail(photo: photo, status: .waiting, isSelected: false, isDepth: true) }
            }
            .frame(maxWidth: photo.hasDepth ? 200 : 120, maxHeight: 170)
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Frame \(index + 1)" + (photo.time.map { String(format: ", %.1f s", $0.seconds) } ?? "")).font(.callout.weight(.medium)).monospacedDigit()
                    Spacer()
                    Button("Close", systemImage: "xmark") { maker.select(nil) }.labelStyle(.iconOnly)
                }
                if photo.hasDepth { Text("LiDAR: red is near, blue is 5 m away, black is unknown.").font(.caption).foregroundStyle(.secondary) }
                if let symbol = status.symbol { Label(status.title, systemImage: symbol).font(.callout.weight(.semibold)).foregroundStyle(status.color) }
                if let advice = status.advice { Text(advice).font(.caption).fixedSize(horizontal: false, vertical: true) }
            }
        }
        .padding(10).background(.regularMaterial, in: .rect(cornerRadius: 12))
    }
}

private struct SplatCanvas: UIViewRepresentable {
    let viewport: Viewport
    /// Someone tapped the camera of a frame, or nothing.
    let tapped: (Int?) -> Void

    func makeUIView(context: Context) -> Canvas { Canvas(viewport) }
    func updateUIView(_ view: Canvas, context: Context) { view.tapped = tapped }
    static func dismantleUIView(_ view: Canvas, coordinator: ()) { view.viewport.setVisible(false); view.viewport.attach(nil) }

    final class Canvas: UIView, UIGestureRecognizerDelegate {
        let viewport: Viewport
        var tapped: (Int?) -> Void = { _ in }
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
            for gesture in [turn, pan, UITapGestureRecognizer(target: self, action: #selector(tap)), UIPinchGestureRecognizer(target: self, action: #selector(zoom))] { gesture.delegate = self; addGestureRecognizer(gesture) }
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
        @objc private func tap(_ gesture: UITapGestureRecognizer) {
            let place = gesture.location(in: self), scale = metal.contentsScale
            tapped(viewport.photo(at: SIMD2(Float(place.x * scale), Float(place.y * scale)), radius: Float(24 * scale)))
        }
        @objc private func zoom(_ gesture: UIPinchGestureRecognizer) {
            let factor = Float(max(gesture.scale, 0.2))
            gesture.scale = 1
            viewport.change { $0.approach(by: factor) }
        }

        func gestureRecognizer(_ gesture: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool { true }
    }
}
