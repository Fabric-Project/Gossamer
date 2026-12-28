import GossamerCore
import SwiftUI

/// Chooses what a splat is made of and with, then shows it while it is made, and after. Drag to turn, drag with two fingers to
/// move, pinch to zoom.
@available(iOS 18, *) struct SplatView: View, SettingControls
{
    @ObservedObject var model: CaptureModel
    let take: CaptureModel.Saved
    @State private var maker = SplatMaker()
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase

    /// Whether there is nothing to see in 3D yet
    private var isChoosing: Bool
    {
        switch maker.step
        {
        case .picking, .choosing: true
        default: false
        }
    }

    var body: some View
    {
        NavigationStack {
            VStack(spacing: 0) {
                SplatCanvas(viewport: maker.viewport) { maker.select($0) }
                    .overlay(alignment: .top) {
                        if let i = maker.selection, maker.photos.indices.contains(i) { FrameCard(maker: maker, index: i).padding(10) }
                    }
                    .frame(height: !isChoosing ? nil : maker.isRecorded ? 220 : 0) // What the phone recorded, above the settings
                if isChoosing
                {
                    settings
                }
                Divider()
                FrameStrip(maker: maker)
                bottom.padding(.horizontal).padding(.bottom, 8)
            }
            .navigationTitle(isChoosing ? "New Splat" : "Splat").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                ToolbarItemGroup(placement: .primaryAction) {
                    if !isChoosing
                    {
                        Toggle("Cameras", systemImage: "camera", isOn: $maker.showsCameras)
                    }
                    if let url = maker.exported
                    {
                        ShareLink(item: url)
                    }
                }
            }
        }
        .task {
            model.pauseCameras(true)
            maker.pick(take.url, frames: model.splatOptions.frames)
        }
        #if DEBUG // To test on a phone from a Mac: "1", or "full" for the largest settings
            .task {
                if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] == "full"
                {
                    model.splatOptions.preset = .full
                    model.splatOptions.frames = 120
                }
            }
            .onChange(of: maker.step) {
                if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] != nil, maker.step == .choosing
                {
                    maker.make(take.url, model.splatOptions)
                }
            }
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

    private var settings: some View
    {
        let options = model.splatOptions
        let count = maker.photos.isEmpty ? options.frames : maker.photos.count
        let least = max(1000 / Double(count), 1)
        let most = min(10_000 / Double(count), TrainingOptions.mostStepsPerPhoto)
        let steps = options.steps(photos: count)
        return ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                choice(
                    "Preset", $model.splatOptions.preset, SplatOptions.Preset.allCases,
                    options.preset == nil ? "Your own mix of settings." : "Sets image size, matches, retries and steps.",
                    "Fast is for a quick look. Balanced suits most takes. Full takes the longest, the most memory, and warms up this iPhone the most."
                ) { $0.rawValue }
                Divider()
                choice(
                    "Frames", $model.splatOptions.frames, SplatOptions.allFrames, "Aims for \(options.frames) sharp frames of the movie.",
                    "How many frames to take of the movie, the sharpest ones, evenly along the camera's way. More can fill gaps, but finding the cameras takes longer."
                ) { "\($0)" }
                choice(
                    "Image Size", $model.splatOptions.longestSide, SplatOptions.allSides, "Up to \(options.longestSide) pixels.",
                    "How large the pictures are that the splat learns from. Larger ones show finer detail, but take longer and need more memory. Finding the cameras does not depend on it."
                ) { "\($0)" }
                if model.cameras?.depth != nil
                {
                    choice(
                        "LiDAR Depth", $model.splatOptions.usesLidar, [true, false],
                        options.usesLidar ? "Adds points to start from, and keeps splats on surfaces." : "Goes by the pictures alone.",
                        "LiDAR measured how far things are. That helps with plain walls and few pictures. Turn it off if surfaces come out in the wrong place, as with glass and mirrors."
                    ) { $0 ? "On" : "Off" }
                }
                choice(
                    "Pose Match Count", $model.splatOptions.matches, MatchCount.allCases, options.matches.note,
                    "To find where each picture was taken, Gossamer looks for the same details in several of them. This is how many it compares. More can help if pictures overlap little."
                ) { $0.title }
                choice(
                    "Pose Retry", $model.splatOptions.retries, [0, 1, 2],
                    options.retries == 0
                        ? "Pictures that don't fit at first are left out." : "Tries again to place pictures that don't fit at first.",
                    "Some pictures can't be tied to the rest at first. This is how often Gossamer tries again once it knows more. It takes no time if all of them fit."
                ) { "\($0)" }
                amount(
                    "Training Steps", $model.splatOptions.stepsPerPhoto, most < 1.05 * least ? nil : least...most,
                    usual: TrainingOptions.usualStepsPerPhoto,
                    "\(steps.formatted()) steps for \(count) frames. Sees each about \(Int(TrainingOptions.looks(steps: steps, photos: count).rounded())) times.",
                    "How long the splat learns from the pictures. More brings out detail, but the time grows with it. With few pictures, more makes other views worse, so the slider stops before that."
                )
                choice(
                    "Color Detail (SH)", $model.splatOptions.degree, [0, 1, 2, 3], degreeNote(options.degree),
                    "How much a color may change with the direction you look from, as on shiny things. This is the degree of the spherical harmonics. Lower ones make smaller files."
                ) { "\($0)" }
                amount(
                    "Splat Density", $model.splatOptions.density, 0...1, usual: 0.5,
                    densityNote(options.density) + " At most 500,000 on an iPhone.",
                    "How many splats to make, compared with what the scene asks for. That is known once part of the training is done. Fewer go where they are needed most, and make a smaller file. More take longer and need more memory, and don't always look better."
                )
                holdOut($model.splatOptions.holdsOut)
            }
            .padding()
        }
    }

    // MARK: Below

    @ViewBuilder private var bottom: some View
    {
        VStack(spacing: 8) {
            switch maker.step
            {
            case .picking(let share): ProgressView("Picking the sharpest frames…", value: share)
            case .choosing:
                wide("Make Splat") { maker.make(take.url, model.splatOptions) }.buttonStyle(.borderedProminent)
                note("Takes a few minutes and warms up this iPhone. Pauses while you use another app.")
            case .working(let title, let share, let remaining):
                ProgressView(value: share) {
                    Text(title)
                } currentValueLabel: {
                    if remaining > 0
                    {
                        Text("About \(Duration.seconds(remaining.rounded()), format: .units(width: .wide, maximumUnitCount: 1)) left")
                    }
                }
                if maker.splatCount > 0
                {
                    Text("\(maker.splatCount.formatted()) splats").font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
                LossGraph(losses: maker.losses)
                wide("Cancel") { maker.changeSettings() }.buttonStyle(.bordered)
            case .done(let splats, let match, let heldMatch):
                Text("\(splats.formatted()) splats").font(.callout)
                Text(
                    String(format: "Photo match %.1f dB", match) + (heldMatch.map { String(format: ", held-out match %.1f dB", $0) } ?? "")
                ).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                LossGraph(losses: maker.losses)
                wide("Change Settings and Redo") { maker.changeSettings() }.buttonStyle(.bordered).disabled(maker.exported == nil)
            case .failed(let reason):
                Text(reason).font(.callout).multilineTextAlignment(.center)
                if !maker.photos.isEmpty
                {
                    wide("Change Settings and Redo") { maker.changeSettings() }.buttonStyle(.borderedProminent)
                }
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View
    {
        Button(action: action) { Text(title).frame(maxWidth: .infinity) }.controlSize(.large)
    }
}
