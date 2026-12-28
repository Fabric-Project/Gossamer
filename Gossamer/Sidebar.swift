import Charts
import GossamerCore
import SwiftUI
import simd

struct Sidebar: View
{
    @Bindable var session: Session

    var body: some View
    {
        VStack(alignment: .leading, spacing: 18) {
            switch session.phase
            {
            case .choosing: choosing
            case .working: working
            case .finished: finished
            case .failed(let message): failed(message)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder private var choosing: some View
    {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                choice(
                    "Preset", $session.preset, Preset.allCases,
                    session.preset == nil ? "Your own mix of settings." : "Sets image size, matches, retries and steps.",
                    "Fast is for a quick look. Balanced suits most photos. Full uses every pixel, the most matches and the longest training: it takes several times as long, and the most memory."
                ) { $0.rawValue }
                Divider()
                choice(
                    "Image Type / Lens", $session.lens, LensKind.allCases, session.lens.note,
                    "What took the pictures. Automatic reads the file, then looks at the picture. Choose Fisheye yourself for action cameras, which it can't always tell. Gossamer then works out exactly how the lens bends things."
                ) { $0.title }.disabled(session.isReading)
                if session.hasMovies
                {
                    choice(
                        "Movie Frames", $session.frames, [nil, 100, 200, 400] as [Int?],
                        session.frames == nil ? "Goes by how far the camera moves." : "Aims for \(session.frames!) sharp frames per movie.",
                        "How many frames to take of each movie, the sharpest ones, evenly along the camera's way. More can fill gaps, but finding the cameras takes longer. A short or still movie may give fewer. A 360° frame becomes six pictures, so there are 200 at most."
                    ) { $0.map { "\($0)" } ?? "Auto" }
                    .disabled(session.isReading)
                }
                choice(
                    "Image Size", $session.size, TrainingSize.allCases, session.size.note,
                    "How large the pictures are that the splat learns from. Larger ones show finer detail, but take longer and need more memory. Finding the cameras does not depend on it."
                ) { $0.rawValue }
                choice(
                    "Pose Match Count", $session.matches, MatchCount.allCases, session.matches.note,
                    "To find where each picture was taken, Gossamer looks for the same details in several of them. This is how many it compares. More can help if pictures overlap little."
                ) { $0.title }
                choice(
                    "Pose Retry", $session.retries, [0, 1, 2],
                    session.retries == 0
                        ? "Pictures that don't fit at first are left out." : "Tries again to place pictures that don't fit at first.",
                    "Some pictures can't be tied to the rest at first. This is how often Gossamer tries again once it knows more. It takes no time if all of them fit."
                ) { "\($0)" }
                amount(
                    "Training Steps", $session.stepsPerPhoto, session.stepsRange, usual: TrainingOptions.usualStepsPerPhoto, stepsNote,
                    "How long the splat learns from the pictures. Auto takes 4 steps per picture, and at least 1,000, so that a large set gets as much attention as a small one. More brings out detail, but the time grows with it. With few pictures, more makes other views worse, so the slider stops before that."
                )
                choice(
                    "Color Detail (SH)", $session.degree, [0, 1, 2, 3], Self.degreeNote(session.degree),
                    "How much a color may change with the direction you look from, as on shiny things. This is the degree of the spherical harmonics. Lower ones make smaller files."
                ) { "\($0)" }
                amount(
                    "Splat Density", $session.density, 0...1, usual: 0.5, densityNote,
                    "How many splats to make, compared with what the scene asks for. That is known once part of the training is done. Fewer go where they are needed most, and make a smaller file. More take longer and need more memory, and don't always look better."
                )
                check(
                    "Hold Out", $session.holdsOut,
                    session.holdsOut
                        ? "Keeps 1 in 8 pictures out of training, and compares the splat with them." : "Trains on all pictures.",
                    "Shows how good views look that the splat never learned from, in dB next to the match with its own pictures. That is the number to compare settings by. The pictures still help to place the cameras, so it is a little optimistic. Turn it off for the best splat."
                )
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        VStack(spacing: 8) {
            if session.photos.count < 50
            {
                note("With fewer than 50 pictures, some may be left out, and parts may be missing or blurry.").padding(.bottom, 4)
            }
            wide("Make Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).controlSize(.large)
                .keyboardShortcut(.defaultAction)
                .disabled(session.photos.count < 3 || session.isReading)
            note(Self.duration(session.estimate))
        }
    }

    private var stepsNote: String
    {
        guard !session.photos.isEmpty else
        {
            return "Depends on how many pictures there are."
        }
        let looks = Int(TrainingOptions.looks(steps: session.steps, photos: session.photos.count).rounded())
        return
            "\(session.steps.formatted()) steps for \(session.count(session.photos.count)). Sees each \(looks == 1 ? "once" : "about \(looks) times")."
    }

    private var densityNote: String
    {
        let share = TrainingOptions.splatShare(density: session.density)
        return share == 1
            ? "As many splats as the scene asks for."
            : "About \(share.formatted(.number.precision(.significantDigits(2))))× as many splats as the scene asks for."
    }

    private static func degreeNote(_ degree: Int) -> String
    {
        switch degree
        {
        case 0: "The same color from everywhere. Files are 73% smaller."
        case 1: "Soft changes with direction. Files are 58% smaller."
        case 2: "Clearer changes with direction. Files are 34% smaller."
        default: "The most shine and reflections."
        }
    }

    /// `text` is about the value that is chosen, `about` explains the setting on demand.
    private func choice<Value: Hashable>(
        _ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String
    ) -> some View
    {
        choice(
            title, Binding<Value?>(get: { value.wrappedValue }, set: { if let new = $0 { value.wrappedValue = new } }), all, text, about,
            name: name)
    }

    private func choice<Value: Hashable>(
        _ title: String, _ value: Binding<Value?>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String
    ) -> some View
    {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(title == "Preset" ? .headline : .sectionTitle)
                Spacer()
                InfoButton(title: title, text: about)
            }
            Picker(title, selection: value) { ForEach(all, id: \.self) { Text(name($0)).tag(Value?.some($0)) } }.pickerStyle(.segmented)
                .labelsHidden().controlSize(.small)
            note(text)
        }
    }

    /// A slider whose steps feel alike: each multiplies what it stands for. It can't move if `range` is nil.
    private func amount(
        _ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>?, usual: Double, _ text: String, _ about: String
    ) -> some View
    {
        let isLinear = range?.lowerBound == 0
        let bounds = range ?? 0...1
        func place(_ x: Double) -> Double
        {
            isLinear ? x : log(max(x, 1e-9) / bounds.lowerBound) / log(bounds.upperBound / bounds.lowerBound)
        }
        let place = Binding<Double>(
            get: { range == nil ? 0 : min(max(place(value.wrappedValue), 0), 1) },
            set: { new in
                let rest = min(max(place(usual), 0), 1)
                value.wrappedValue =
                    abs(new - rest) < 0.02
                    ? usual : isLinear ? (new * 100).rounded() / 100 : bounds.lowerBound * pow(bounds.upperBound / bounds.lowerBound, new)
            })
        return VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(.sectionTitle)
                Spacer()
                if value.wrappedValue == usual
                {
                    Text("Auto").font(.caption).foregroundStyle(.secondary)
                }
                else
                {
                    Button("Auto") { value.wrappedValue = usual }.buttonStyle(.link).font(.caption).help("Back to Auto")
                }
                InfoButton(title: title, text: about)
            }
            HStack(spacing: 8) {
                Text("Less").font(.caption2).foregroundStyle(.secondary)
                Slider(value: place, in: 0...1).labelsHidden().accessibilityLabel(title).accessibilityValue(text)
                Text("More").font(.caption2).foregroundStyle(.secondary)
            }
            .controlSize(.small).disabled(range == nil)
            note(text)
        }
    }

    private func check(_ title: String, _ isOn: Binding<Bool>, _ text: String, _ about: String) -> some View
    {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Toggle(title, isOn: isOn).font(.sectionTitle)
                Spacer(minLength: 8)
                InfoButton(title: title, text: about)
            }
            note(text)
        }
    }

    private func note(_ text: String) -> some View
    {
        Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder private var working: some View
    {
        Text("Making your splat").font(.title3.weight(.semibold))
        steps
        TimelineView(.periodic(from: session.began, by: 1)) { now in
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                row(
                    "Time so far",
                    Duration.seconds(max(now.date.timeIntervalSince(session.began), 0)).formatted(.time(pattern: .minuteSecond)))
                if let progress = session.progress
                {
                    row("Time left", Self.duration(progress.remaining))
                }
                if session.splatCount > 0
                {
                    row("Splats", session.splatCount.formatted())
                }
                if let last = session.losses.last
                {
                    row("Loss", last.loss.formatted(.number.precision(.fractionLength(3))))
                }
            }
            .font(.callout)
        }
        LossGraph(losses: session.losses)
        leftOut
        Spacer()
        if session.hasCameras
        {
            hint
        }
        wide("Cancel") { session.cancel() }.controlSize(.large).keyboardShortcut(.cancelAction)
    }

    @ViewBuilder private var finished: some View
    {
        VStack(alignment: .leading, spacing: 4) {
            Text("Your splat is ready").font(.title3.weight(.semibold))
            Text(
                "\(session.splatCount.formatted()) splats from \(session.count(session.photos.count - session.leftOutCount - session.heldCount))"
            ).foregroundStyle(.secondary)
        }
        leftOut
        details
        LossGraph(losses: session.losses)
        Spacer()
        hint
        VStack(spacing: 8) {
            wide(session.isExporting ? "Exporting…" : session.isSaved ? "Export Again…" : "Export…") { session.export() }
                .buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction).disabled(
                    session.isExporting)
            wide("Change Settings and Redo") { session.changeSettings() }.disabled(session.isExporting)
            wide("New Splat") { session.startOver() }.disabled(session.isExporting)
        }
        .controlSize(.large)
    }

    @ViewBuilder private func failed(_ message: String) -> some View
    {
        Label("No splat this time", systemImage: "exclamationmark.triangle").font(.title3.weight(.semibold))
        Text(message).fixedSize(horizontal: false, vertical: true)
        Spacer()
        VStack(spacing: 8) {
            wide("Back to Photos") { session.changeSettings() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white)
                .keyboardShortcut(.defaultAction)
            wide("New Splat") { session.startOver() }
        }
        .controlSize(.large)
    }

    private var steps: some View
    {
        VStack(alignment: .leading, spacing: 14) {
            ForEach(SplatStep.allCases, id: \.self) { step in
                let current = session.progress?.step.rawValue ?? 0
                let isCurrent = step.rawValue == current
                let isDone = step.rawValue < current
                VStack(alignment: .leading, spacing: 5) {
                    Label(step.title, systemImage: isDone ? "checkmark.circle.fill" : isCurrent ? "circle.dotted" : "circle")
                        .fontWeight(isCurrent ? .semibold : .regular).foregroundStyle(isCurrent || isDone ? .primary : .secondary)
                    if isCurrent
                    {
                        ProgressView(value: min(max(session.progress?.fraction ?? 0, 0), 1)).accessibilityLabel(step.title)
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityValue(isDone ? "Done" : isCurrent ? "In progress" : "Waiting")
            }
        }
    }

    @ViewBuilder private var leftOut: some View
    {
        if session.found != nil
        {
            let missing = session.leftOutCount
            let total = session.photos.count
            if missing == 0
            {
                Label("All \(session.count(total)) \(session.heldCount > 0 ? "placed" : "used")", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.secondary)
            }
            else
            {
                VStack(alignment: .leading, spacing: 6) {
                    Label("\(session.count(missing)) of \(total.formatted()) left out", systemImage: "xmark.circle.fill").foregroundStyle(
                        .red)
                    if missing * 5 > total
                    {
                        Text("Parts of the scene may be missing. More photos with smaller steps in between would help.").font(.callout)
                            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    if !session.showsProblems
                    {
                        Button("Show Which and Why") {
                            session.showsProblems = true
                            session.select(session.problems.first)
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder private var details: some View
    {
        if let found = session.found
        {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                if let match = session.photoMatch
                {
                    row("Photo match", String(format: "%.1f dB", match))
                        .help(
                            "How close the splat comes to the photos it learned from (PSNR). Higher is closer. Compare it only between splats of the same photos: with more photos to satisfy it can drop, though the splat got better."
                        )
                }
                if let match = session.heldMatch
                {
                    row("Held-out match", String(format: "%.1f dB, %@", match, session.count(session.heldCount)))
                        .help(
                            "The same for photos that were kept out of training. It tells how good new views look, so compare settings by this."
                        )
                }
                if let loss = session.finalLoss
                {
                    row("Final loss", loss.formatted(.number.precision(.fractionLength(3)))).help(
                        "What training made as small as it could: how far the splat is from its photos. Lower is closer. Compare it only between splats of the same photos and image size."
                    )
                }
                row(
                    "Camera fit",
                    (found.medianError < 0.5 ? "Very good" : found.medianError < 1 ? "Good" : "Rough")
                        + String(format: ", %.1f px off", found.medianError))
                row(
                    "Lens correction",
                    found.largestCorrection > 0 ? String(format: "Up to %.1f%% of width", found.largestCorrection * 100) : "Not needed")
                row(
                    "Exposure differences",
                    found.largestColorChange > 0.02 ? "Up to \(Int((found.largestColorChange * 100).rounded()))%" : "None")
                row("Time", Duration.seconds(session.duration).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))
            }
            .font(.callout)
        }
    }

    private func row(_ name: String, _ value: String) -> some View
    {
        GridRow {
            Text(name).foregroundStyle(.secondary)
            Text(value).monospacedDigit()
        }
    }

    private var hint: some View
    {
        Text("Click a photo or camera to look through it. Drag to turn, pinch to zoom, scroll with two fingers to move.").font(.callout)
            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View
    {
        Button(action: action) { Text(title).frame(maxWidth: .infinity) }
    }

    /// Rounded as much as an estimate deserves.
    private static func duration(_ seconds: Double) -> String
    {
        if seconds < 10
        {
            return "A few seconds"
        }
        if seconds < 55
        {
            return "About \(Int((seconds / 5).rounded(.up)) * 5) seconds"
        }
        let minutes = (seconds / 30).rounded() / 2
        return minutes == 1 ? "About 1 minute" : "About \(minutes.formatted()) minutes"
    }
}
