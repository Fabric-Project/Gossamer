import GossamerCore
import SwiftUI
import simd

struct Sidebar: View, SettingControls
{
    @Bindable var session: Session

    var body: some View
    {
        VStack(alignment: .leading, spacing: 18) {
            switch session.phase
            {
            case .choosing:
                if let movies = session.movies
                {
                    choosingClip(movies)
                }
                else
                {
                    choosing
                }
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
                preset
                box {
                    imageSize
                    matching
                    steps(
                        "Auto takes 4 steps per picture, and at least 1,000, so that a large set gets as much attention as a small one. More brings out detail, but the time grows with it. From 100 pictures on, other views get better up to about 50 steps per picture. With few pictures, more makes them worse, so the slider stops before that.",
                        $session.stepsPerPhoto, usual: TrainingOptions.usualStepsPerPhoto)
                    splatSettings
                    holdOut($session.holdsOut)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        VStack(spacing: 8) {
            if session.photos.count < 50
            {
                note("With fewer than 50 pictures, some may be left out, and parts may be missing or blurry.").padding(.bottom, 4)
            }
            note(Self.duration(session.estimate))
        }
    }

    private var preset: some View
    {
        choice(
            "Preset", $session.preset, Preset.allCases,
            session.preset == nil
                ? "Your own mix of settings." : session.choosesMatching ? "Sets image size, matches, retries and steps." : "Sets image size and steps.",
            "Fast is for a quick look. Balanced suits most \(session.movies == nil ? "photos" : "movies"). Full uses every pixel, the most matches and the longest training: it takes several times as long, and the most memory."
        ) { $0.rawValue }
    }

    private func box(@ViewBuilder _ settings: () -> some View) -> some View
    {
        GroupBox {
            VStack(alignment: .leading, spacing: 20) { settings() }.padding(8).frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    @ViewBuilder private var matching: some View
    {
        if session.choosesMatching
        {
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
        }
    }

    private var imageSize: some View
    {
        choice(
            "Image Size", $session.size, TrainingSize.allCases, session.size.note,
            "How large the pictures are that the splat learns from. Larger ones show finer detail, but take longer and need more memory. Finding the cameras does not depend on it."
        ) { $0.rawValue }
    }

    /// `rest` goes on about how many there are.
    private func steps(_ rest: String, _ value: Binding<Double>, usual: Double) -> some View
    {
        amount("Training Steps", value, session.stepsRange, usual: usual, stepsNote, "How long the splat learns from the pictures. " + rest)
    }

    @ViewBuilder private var splatSettings: some View
    {
        choice(
            "Color Detail (SH)", $session.degree, [0, 1, 2, 3], degreeNote(session.degree),
            "How much a color may change with the direction you look from, as on shiny things. This is the degree of the spherical harmonics. Lower ones make smaller files."
        ) { "\($0)" }
        amount(
            "Splat Density", $session.density, 0...1, usual: 0.5, densityNote,
            "How many splats to make, compared with what the scene asks for. That is known once part of the training is done. Fewer go where they are needed most, and make a smaller file. More take longer and need more memory, and don't always look better."
        )
    }

    @ViewBuilder private func choosingClip(_ movies: MovieSet) -> some View
    {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                preset
                box { part(of: movies) }
                box {
                    imageSize
                    check(
                        "Cameras Moved", $session.camerasMove,
                        session.camerasMove ? "Calculates the camera pose for every frame." : "Treats each camera as stationary. A second lens is used if Gossamer Capture recorded where it is.",
                        "Turn this on if someone held the cameras, even if they tried to stand still. Leave it off for cameras on stands, which are found more exactly that way and may be farther apart. Movies of Gossamer Capture tell by themselves."
                    )
                    matching
                    steps(
                        "Auto takes 12.5 steps per frame, which is 3,000 for 2 seconds of 4 cameras at 30 frames per second, and at least 1,000. More brings out detail, but the time grows with it.",
                        $session.stepsPerFrame, usual: MovieSettings.usualStepsPerFrame)
                    splatSettings
                    holdOutCamera(movies)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        let memory = session.clipMemory
        VStack(spacing: 8) {
            if movies.movies.count < 4
            {
                note("With 4 or more movies, less will be missing or blurry.").padding(.bottom, 4)
            }
            if !memory.fits
            {
                Text(
                    "Needs \(memory.bytes.formatted(.byteCount(style: .memory))) for the frames, too much for this Mac. Choose a shorter length or a smaller image size."
                ).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true).padding(.bottom, 4)
            }
            note(Self.duration(session.estimate))
        }
    }

    @ViewBuilder private func part(of movies: MovieSet) -> some View
    {
        moment(
            "Start", $session.clipStart, 0...max(movies.length - 0.5, 0.1), "Or drag the yellow part below.",
            "Where the moving splat begins, counted from when the last movie starts. The movies have \(Self.seconds(movies.length)) in common."
        )
        moment(
            "Length", $session.clipLength,
            Session.clipLengths.lowerBound...min(max(movies.length, 1), Session.clipLengths.upperBound),
            "Of the \(Self.seconds(movies.length)) that all movies share.",
            "How long the moving splat plays. All its frames are in memory while it trains, so time and memory grow with the length. 2 seconds are a good first try."
        )
    }

    private func holdOutCamera(_ movies: MovieSet) -> some View
    {
        let isPossible = movies.fileCount >= 4
        return check(
            "Hold Out", isPossible ? $session.holdsOut : .constant(false),
            !isPossible
                ? "Needs at least 4 cameras."
                : session.holdsOut ? "Keeps one camera out of training, and compares the splat with it." : "Trains on all cameras.",
            "Shows how good a view looks that the splat never learned from, in dB next to the match with its own movies. That is the number to compare settings by. The camera closest to the others is kept out, with all its lenses. It still helps to place the others. Turn it off for the best splat: with few cameras, each one counts.",
            isDisabled: !isPossible
        )
    }

    private static func seconds(_ value: Double) -> String
    {
        String(format: "%.1f seconds", value)
    }

    private func moment(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>, _ text: String, _ about: String)
        -> some View
    {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(.sectionTitle)
                Spacer()
                Text(Self.seconds(value.wrappedValue)).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                InfoButton(title: title, text: about)
            }
            Slider(value: value, in: range).labelsHidden().controlSize(.small).accessibilityLabel(title)
            note(text)
        }
    }

    private var stepsNote: String
    {
        let count = session.pictureCount
        guard count > 0 else
        {
            return "Depends on how many pictures there are."
        }
        let looks = Int(TrainingOptions.looks(steps: session.steps, photos: count).rounded())
        return
            "\(session.steps.formatted()) steps for \(session.movies == nil ? session.count(count) : "\(count.formatted()) frames"). Sees each \(looks == 1 ? "once" : "about \(looks) times")."
    }

    private var densityNote: String
    {
        let share = TrainingOptions.splatShare(density: session.density)
        // Splats that move also fade where few cameras ask for them, so there is no telling how many are left.
        if session.movies != nil, share != 1
        {
            return share < 1 ? "Fewer splats than the scene asks for." : "More splats than the scene asks for, up to about twice as many."
        }
        return densityNote(session.density)
    }

    @ViewBuilder private var working: some View
    {
        Text(session.isOpening ? "Opening your splat" : session.isPaused ? "Paused" : session.isRefining ? "Training more" : "Making your splat").font(.title3.weight(.semibold))
        steps
        TimelineView(.periodic(from: session.began, by: 1)) { now in
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                row(
                    "Time so far",
                    Duration.seconds(max((session.pausedSince ?? now.date).timeIntervalSince(session.began), 0)).formatted(.time(pattern: .minuteSecond)))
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
            wide(session.isExporting ? "Exporting…" : session.isExported ? "Export Again…" : "Export…") { session.export() }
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
            wide(session.movies != nil ? "Back to Movies" : "Back to Photos") { session.changeSettings() }.buttonStyle(.borderedProminent)
                .tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction)
            wide("New Splat") { session.startOver() }
        }
        .controlSize(.large)
    }

    private var steps: some View
    {
        VStack(alignment: .leading, spacing: 14) {
            let titles = session.stepTitles
            ForEach(titles.indices, id: \.self) { step in
                let current = session.progress?.step ?? 0
                let isCurrent = step == current
                let isDone = step < current
                VStack(alignment: .leading, spacing: 5) {
                    Label(titles[step], systemImage: isDone ? "checkmark.circle.fill" : isCurrent ? "circle.dotted" : "circle")
                        .fontWeight(isCurrent ? .semibold : .regular).foregroundStyle(isCurrent || isDone ? .primary : .secondary)
                    if isCurrent
                    {
                        ProgressView(value: min(max(session.progress?.fraction ?? 0, 0), 1)).accessibilityLabel(titles[step])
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
                    found.medianError == 0 ? "Not known" : (found.medianError < 0.5 ? "Very good" : found.medianError < 1 ? "Good" : "Rough")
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
        Text(
            "Click a \(session.movies != nil ? "movie" : "photo") or camera to look through it. Drag to turn, pinch to zoom, scroll with two fingers to move."
        ).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View
    {
        Button(action: action) { Text(title).frame(maxWidth: .infinity) }
    }

    /// Rounded as much as an estimate deserves.
    static func duration(_ seconds: Double) -> String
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
