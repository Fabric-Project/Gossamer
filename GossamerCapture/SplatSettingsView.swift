import GossamerCore
import SwiftUI

/// What a splat is made with: a preset, and all that it stands for on demand.
struct SplatSettingsView: View, SettingControls
{
    @Binding var options: SplatOptions
    /// How many frames were picked, 0 until that is known
    let photoCount: Int
    let hasDepth: Bool
    @State private var showsAll = false

    var body: some View
    {
        VStack(alignment: .leading, spacing: 12) {
            preset
            Button {
                withAnimation { showsAll.toggle() }
            } label: {
                HStack {
                    Text("Advanced Settings")
                    Spacer()
                    Image(systemName: "chevron.right").rotationEffect(.degrees(showsAll ? 90 : 0)).foregroundStyle(.secondary)
                }
                .font(.subheadline).contentShape(.rect)
            }
            .buttonStyle(.plain).accessibilityValue(showsAll ? "Open" : "Closed")
            if showsAll
            {
                ScrollView { all.padding(.bottom) }
            }
        }
        .padding(.horizontal)
    }

    private var preset: some View
    {
        VStack(alignment: .leading, spacing: 6) {
            Picker("Preset", selection: $options.preset) {
                ForEach(SplatOptions.Preset.allCases, id: \.self) { Text($0.rawValue).tag(SplatOptions.Preset?.some($0)) }
            }
            .pickerStyle(.segmented)
            note(options.preset?.note ?? "Your own mix of settings.")
        }
    }

    private var all: some View
    {
        VStack(alignment: .leading, spacing: 24) {
            pictures
            cameras
            training
            holdOut($options.holdsOut)
        }
    }

    @ViewBuilder private var pictures: some View
    {
        choice(
            "Frames", $options.frames, SplatOptions.allFrames, "Aims for \(options.frames) sharp frames of the movie.",
            "How many frames to take of the movie, the sharpest ones, evenly along the camera's way. More can fill gaps, but finding the cameras takes longer."
        ) { "\($0)" }
        choice(
            "Image Size", $options.longestSide, SplatOptions.allSides, "Up to \(options.longestSide) pixels.",
            "How large the pictures are that the splat learns from. Larger ones show finer detail, but take longer and need more memory. Finding the cameras does not depend on it."
        ) { "\($0)" }
        if hasDepth
        {
            choice(
                "LiDAR Depth", $options.usesLidar, [true, false],
                options.usesLidar ? "Adds points to start from, and keeps splats on surfaces." : "Goes by the pictures alone.",
                "LiDAR measured how far things are. That helps with plain walls and few pictures. Turn it off if surfaces come out in the wrong place, as with glass and mirrors."
            ) { $0 ? "On" : "Off" }
        }
    }

    @ViewBuilder private var cameras: some View
    {
        choice(
            "Pose Match Count", $options.matches, MatchCount.allCases, options.matches.note,
            "To find where each picture was taken, Gossamer looks for the same details in several of them. This is how many it compares. More can help if pictures overlap little."
        ) { $0.title }
        choice(
            "Pose Retry", $options.retries, [0, 1, 2],
            options.retries == 0 ? "Pictures that don't fit at first are left out." : "Tries again to place pictures that don't fit at first.",
            "Some pictures can't be tied to the rest at first. This is how often Gossamer tries again once it knows more. It takes no time if all of them fit."
        ) { "\($0)" }
    }

    @ViewBuilder private var training: some View
    {
        let count = photoCount == 0 ? options.frames : photoCount
        let least = max(1000 / Double(count), 1)
        let most = min(10_000 / Double(count), TrainingOptions.mostStepsPerPhoto)
        let steps = options.steps(photos: count)
        amount(
            "Training Steps", $options.stepsPerPhoto, most < 1.05 * least ? nil : least...most, usual: TrainingOptions.usualStepsPerPhoto,
            "\(steps.formatted()) steps for \(count) frames. Sees each about \(Int(TrainingOptions.looks(steps: steps, photos: count).rounded())) times.",
            "How long the splat learns from the pictures. More brings out detail, but the time grows with it. With few pictures, more makes other views worse, so the slider stops before that."
        )
        choice(
            "Color Detail (SH)", $options.degree, [0, 1, 2, 3], degreeNote(options.degree),
            "How much a color may change with the direction you look from, as on shiny things. This is the degree of the spherical harmonics. Lower ones make smaller files."
        ) { "\($0)" }
        amount(
            "Splat Density", $options.density, 0...1, usual: 0.5, densityNote(options.density) + " At most 500,000 on an iPhone.",
            "How many splats to make, compared with what the scene asks for. That is known once part of the training is done. Fewer go where they are needed most, and make a smaller file. More take longer and need more memory, and don't always look better."
        )
    }
}
