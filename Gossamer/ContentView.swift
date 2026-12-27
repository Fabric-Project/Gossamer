import Charts
import GossamerCore
import simd
import SwiftUI

struct ContentView: View {
    @Bindable var session: Session

    var body: some View {
        Group {
            if session.photos.isEmpty { EmptyScreen(session: session) } else { MainScreen(session: session) }
        }
        .frame(minWidth: 820, minHeight: 560)
        .dropDestination(for: URL.self) { urls, _ in
            guard !session.isWorking else { return false }
            session.add(urls)
            return true
        }
        .alert("The splat could not be exported", isPresented: .init(get: { session.exportError != nil }, set: { if !$0 { session.exportError = nil } })) {} message: {
            Text(session.exportError ?? "")
        }
    }
}

private struct EmptyScreen: View {
    let session: Session

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "photo.on.rectangle.angled").font(.system(size: 52)).foregroundStyle(.secondary)
            Text("Drop photos or a movie here").font(.title2.weight(.semibold))
            Text("Use 50 or more photos of one place or thing, taken from all around it, that overlap a lot. Or walk around it slowly with a movie camera.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            Text("For a splat that moves, drop 3 or more movies of the same moment, from cameras that stand still. Leave their sound on.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            if let problem = session.movieProblem {
                Text(problem).foregroundStyle(.red).multilineTextAlignment(.center).frame(maxWidth: 380)
                Button("Make a Still Splat of Them Instead") { session.useAsPhotos() }.disabled(session.isReading)
            }
            if session.isReading {
                ReadingProgress(session: session).frame(width: 260)
            } else {
                Button("Choose Photos or Movie…") { session.choosePhotos() }.controlSize(.large).keyboardShortcut(.defaultAction)
                if !session.unreadable.isEmpty { Text("Gossamer can't read \(session.unreadable.formatted(.list(type: .and).locale(Locale(identifier: "en")))). The file may be damaged, or show things in a way Gossamer doesn't know yet.").foregroundStyle(.red) }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// The scene above, its photos below, and what to do on the right.
private struct MainScreen: View {
    let session: Session
    @State private var skimmer = Skimmer()

    var body: some View {
        HStack(spacing: 0) {
            VSplitView {
                SceneArea(session: session)
                    .overlay(alignment: .bottomLeading) { GeometryReader { area in Loupe(skimmer: skimmer, frames: session.movieFrames, width: area.size.width).frame(maxHeight: .infinity, alignment: .bottomLeading) } }
                    .frame(maxWidth: .infinity, minHeight: 200, idealHeight: 560, maxHeight: .infinity)
                Group {
                    if let movies = session.movies { MovieTimeline(session: session, movies: movies, skimmer: skimmer, frames: session.movieFrames).id(movies.movies) } else { PhotoArea(session: session) }
                }
                .frame(maxWidth: .infinity, minHeight: 150, idealHeight: 330, maxHeight: .infinity)
            }
            Divider()
            Sidebar(session: session).frame(width: 270)
        }
    }
}

private struct SceneArea: View {
    @Bindable var session: Session

    var body: some View {
        PreviewView(viewport: session.viewport) { session.select($0) }
            .overlay {
                if !session.hasCameras {
                    VStack(spacing: 8) {
                        Image(systemName: "camera.metering.center.weighted").font(.system(size: 34))
                        Text(session.isWorking ? "Looking for the cameras…" : "The cameras and the splat will appear here")
                    }
                    .foregroundStyle(.white.opacity(0.55)).allowsHitTesting(false)
                }
            }
            .overlay(alignment: .topTrailing) {
                if session.hasCameras {
                    HStack(spacing: 6) {
                        Toggle("Cameras", systemImage: "camera", isOn: $session.showsCameras).toggleStyle(.button).help("Show or hide the cameras (⌘K)")
                        Button("Show Everything", systemImage: "arrow.up.left.and.arrow.down.right") { session.viewport.overview() }.help("See all cameras from above (⌘0)")
                    }
                    .padding(6).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8)).padding(10)
                }
            }
            .overlay(alignment: .bottom) { if session.hasClip { Player(session: session).padding(10) } }
            .overlay(alignment: .topLeading) { if let photo = session.selection { PhotoCard(session: session, index: photo).padding(10) } }
    }
}

/// Plays a moving splat, and shows where in it the view is.
private struct Player: View {
    @Bindable var session: Session

    var body: some View {
        let length = session.playLength
        TimelineView(.animation(minimumInterval: 1 / 30, paused: !session.isPlaying)) { _ in
            let moment = session.viewport.moment
            HStack(spacing: 10) {
                Button(session.isPlaying ? "Pause" : "Play", systemImage: session.isPlaying ? "pause.fill" : "play.fill") { session.isPlaying.toggle() }
                    .labelStyle(.iconOnly).buttonStyle(.borderless).frame(width: 18).help("Play or pause (Space)")
                Scrubber(length: length, viewport: session.viewport, moment: moment)
                Text(String(format: "%.1f of %.1f s", moment, length)).font(.callout).monospacedDigit().foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 7).frame(maxWidth: 460).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct Scrubber: View {
    let length: Double
    let viewport: Viewport
    let moment: Double
    /// Where the pointer holds it
    @State private var held: Double?

    var body: some View {
        Slider(value: Binding(get: { held ?? moment }, set: { held = $0; viewport.seek($0) }), in: 0...length) { isHeld in if !isHeld { held = nil } }
            .labelsHidden().accessibilityLabel("Moment")
    }
}

/// The selected photo, and what became of it.
private struct PhotoCard: View {
    let session: Session
    let index: Int

    var body: some View {
        let photo = session.photos[index], status = session.status(index), shot = session.found?.shots.first { $0.photo == index }
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Button("Previous Photo", systemImage: "chevron.left") { session.step(-1) }.help("Previous photo (⌘←)")
                Button("Next Photo", systemImage: "chevron.right") { session.step(1) }.help("Next photo (⌘→)")
                Text(session.name(of: photo)).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 4)
                Button("Close", systemImage: "xmark") { session.select(nil) }.keyboardShortcut(session.isWorking ? nil : .cancelAction).help("Close")
            }
            .labelStyle(.iconOnly).buttonStyle(.borderless)
            Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640).frame(maxWidth: .infinity, maxHeight: 280).id(photo.id)
            if let symbol = status.symbol {
                Label(status.title, systemImage: symbol).font(.callout.weight(.semibold)).foregroundStyle(status.color)
            }
            if let advice = session.movies != nil && status == .doubtful(.fewPoints) ? Self.movieAdvice : status.advice { Text(advice).font(.callout).fixedSize(horizontal: false, vertical: true) }
            if let shot {
                let change = simd_reduce_max(simd_max(shot.gain, 1 / shot.gain)) - 1
                Text("Held in place by \(shot.support.formatted()) \(session.movies != nil ? "matches" : "points")" + (change > 0.02 ? ", colors evened out by up to \(Int((change * 100).rounded()))%" : ""))
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            PhotoDetails(photo: photo).id(photo.id)
        }
        .padding(10).frame(width: 250).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}

private extension PhotoCard {
    static let movieAdvice = "It has little in common with the other movies, so its camera may be in the wrong place, which blurs the splat. Put the cameras closer together, and let each see the floor and the same things in the room."
}

/// What the file says about the photo, on demand.
private struct PhotoDetails: View {
    let photo: PhotoInfo
    @AppStorage("showsPhotoDetails") private var isShown = false
    @State private var details: [PhotoDetail] = []

    var body: some View {
        DisclosureGroup("Info", isExpanded: $isShown) {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 8, verticalSpacing: 3) {
                ForEach(details) { detail in
                    GridRow {
                        Text(detail.name).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                        Text(detail.value).textSelection(.enabled).fixedSize(horizontal: false, vertical: true).frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .padding(.top, 4)
        }
        .font(.caption)
        .task { details = await photo.details() }
    }
}

/// Looking through a movie for its best frames.
private struct ReadingProgress: View {
    let session: Session

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if session.readProgress > 0 {
                Text("Picking the sharpest frames…").font(.callout).foregroundStyle(.secondary)
                ProgressView(value: session.readProgress).accessibilityLabel("Picking the sharpest frames")
            } else { ProgressView().controlSize(.small) }
            Button("Stop") { session.stopReading() }.keyboardShortcut(.cancelAction)
        }
    }
}

/// The same in one line, for the bar above the photos or movies.
struct ReadingBar: View {
    let session: Session

    var body: some View {
        HStack(spacing: 8) {
            if session.readProgress > 0 {
                Text("Picking the sharpest frames…").foregroundStyle(.secondary)
                ProgressView(value: session.readProgress).frame(width: 120).accessibilityLabel("Picking the sharpest frames")
            } else {
                Text("Reading…").foregroundStyle(.secondary)
                ProgressView().controlSize(.small)
            }
            Button("Stop") { session.stopReading() }.controlSize(.small).keyboardShortcut(.cancelAction)
        }
    }
}

extension PhotoStatus {
    var symbol: String? {
        switch self {
        case .waiting: nil
        case .used: "checkmark.circle.fill"
        case .doubtful: "exclamationmark.triangle.fill"
        case .leftOut: "xmark.circle.fill"
        }
    }

    var color: Color { switch self { case .waiting: .secondary; case .used: .green; case .doubtful: .orange; case .leftOut: .red } }

    var title: String {
        switch self {
        case .waiting: ""
        case .used: "Used"
        case .doubtful(.fewPoints): "Used, but loosely placed"
        case .doubtful(.exposure): "Used, but exposed differently"
        case .leftOut(.onlyMatchesLeftOut): "Left out: cut off from the rest"
        case .leftOut(.noMatches): "Left out: no overlap"
        case .leftOut(.unclear): "Left out: place unclear"
        case .leftOut(.noDetail): "Left out: too little detail"
        }
    }

    var advice: String? {
        switch self {
        case .waiting, .used: nil
        case .doubtful(.fewPoints): "It shares little with the other photos, so its camera may be slightly off. More photos nearby would help."
        case .doubtful(.exposure): "It is more than twice as bright or dark as the others. Gossamer evened that out, but some detail is lost. Lock the exposure when you can."
        case .leftOut(.onlyMatchesLeftOut): "It overlaps with a few photos, but those are cut off from the others too. Photos taken in between would connect them."
        case .leftOut(.noMatches): "No other photo shows enough of the same things. Take more photos nearby, with small steps in between."
        case .leftOut(.unclear): "It shares some details with the others, but not enough to agree on one place. That happens when things look alike, or with too few photos nearby."
        case .leftOut(.noDetail): "Blurry, dark, or of something plain, like a bare wall. Hold the camera steady, or include something with texture."
        }
    }
}

/// To put in more pictures or take them out, in the bar above them.
struct AddRemoveButtons: View {
    let session: Session

    var body: some View {
        let what = session.movies == nil ? "photos" : "movies"
        HStack(spacing: 6) {
            Button("Add…", systemImage: "plus") { session.choosePhotos() }.help(session.movies == nil ? "Add photos or a movie (⌘O)" : "Add movies of the same moment (⌘O)")
            Button("Remove All", systemImage: "trash") { session.startOver() }.help("Remove all \(what)")
        }
        .controlSize(.small).disabled(session.isReading)
    }
}

/// All photos in the order they were taken, marked by what became of them.
private struct PhotoArea: View {
    @Bindable var session: Session
    @State private var columns = 1
    @FocusState private var isFocused: Bool
    private static let smallest = 96.0, spacing = 6.0, margin = 10.0

    var body: some View {
        let aspect = Self.usualAspect(session.photos), problems = session.problems, shown = session.showsProblems ? problems : Array(session.photos.indices)
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                if case .choosing = session.phase {
                    AddRemoveButtons(session: session)
                } else if session.found != nil {
                    Picker("Show", selection: $session.showsProblems) {
                        Text("All \(session.photos.count.formatted())").tag(false)
                        Text("Needs Attention \(problems.count.formatted())").tag(true)
                    }
                    .pickerStyle(.segmented).labelsHidden().fixedSize().disabled(problems.isEmpty && !session.showsProblems)
                }
                Spacer()
                if session.isReading { ReadingBar(session: session) } else if session.found != nil {
                    tally(.used, session.statuses.count { $0 == .used }, "used")
                    tally(.doubtful(.fewPoints), session.statuses.count { if case .doubtful = $0 { true } else { false } }, "used with doubts")
                    tally(.leftOut(.unclear), session.leftOutCount, "left out")
                } else {
                    if !session.unreadable.isEmpty { UnreadableButton(names: session.unreadable) }
                    Text(session.count(session.photos.count)).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .frame(minHeight: 22)
            .font(.callout).padding(.horizontal, 12).padding(.vertical, 7)
            Divider()
            ScrollViewReader { reader in
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: Self.smallest, maximum: 140), spacing: Self.spacing)], spacing: Self.spacing) {
                        ForEach(shown, id: \.self) { i in
                            let photo = session.photos[i]
                            Button { session.select(i) } label: { Color.clear.aspectRatio(aspect, contentMode: .fit).overlay { Thumbnail(photo: photo, status: session.status(i), isSelected: session.selection == i).id(photo.id) }.contentShape(Rectangle()) }
                                .buttonStyle(.plain).id(i)
                        }
                    }
                    .padding(Self.margin)
                    .onGeometryChange(for: Double.self) { $0.size.width } action: { columns = max(Int(($0 - 2 * Self.margin + Self.spacing) / (Self.smallest + Self.spacing)), 1) }
                }
                .focusable().focusEffectDisabled().focused($isFocused)
                .onKeyPress(keys: [.leftArrow, .rightArrow, .upArrow, .downArrow], phases: [.down, .repeat]) { press in
                    session.move(press.key == .leftArrow ? -1 : press.key == .rightArrow ? 1 : press.key == .upArrow ? -columns : columns)
                    return .handled
                }
                .onAppear { isFocused = true }
                .onChange(of: session.selection) { _, i in
                    guard let i else { return }
                    isFocused = true
                    withAnimation { reader.scrollTo(i) }
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    /// Of most photos, so that those fill their place. Others fit inside it.
    private static func usualAspect(_ photos: [PhotoInfo]) -> Double {
        let counts = Dictionary(photos.map { (Double($0.width) / Double($0.height), 1) }, uniquingKeysWith: +)
        return min(max(counts.max { ($0.value, $0.key) < ($1.value, $1.key) }?.key ?? 4 / 3, 0.6), 2)
    }

    @ViewBuilder private func tally(_ status: PhotoStatus, _ count: Int, _ what: String) -> some View {
        if count > 0, let symbol = status.symbol {
            HStack(spacing: 4) {
                Image(systemName: symbol).foregroundStyle(status.color)
                Text("\(count.formatted()) \(what)").foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
        }
    }
}

private struct Thumbnail: View {
    let photo: PhotoInfo
    let status: PhotoStatus
    let isSelected: Bool
    var longestSide = 320
    @State private var image: CGImage?

    /// Reading blocks, so it stays away from Swift's own threads.
    private static let queue = {
        let queue = OperationQueue()
        (queue.maxConcurrentOperationCount, queue.qualityOfService) = (4, .utility)
        return queue
    }()

    private var isLeftOut: Bool { if case .leftOut = status { true } else { false } }

    var body: some View {
        Color.secondary.opacity(0.12)
            .aspectRatio(Double(photo.width) / Double(photo.height), contentMode: .fit)
            .overlay { if let image { Image(decorative: image, scale: 1).resizable() } }
            .opacity(isLeftOut ? 0.45 : 1)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay {
                if isSelected { RoundedRectangle(cornerRadius: 6).strokeBorder(.blue, lineWidth: 3) }
                else if status.symbol != nil { RoundedRectangle(cornerRadius: 6).strokeBorder(status.color, lineWidth: status.needsAttention ? 2 : 1) }
            }
            .overlay(alignment: .bottomTrailing) {
                if let symbol = status.symbol { Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13)).padding(5).shadow(radius: 1) }
            }
            .contentShape(Rectangle())
            .accessibilityLabel(photo.name)
            .accessibilityValue(status.title)
            .help(status.title.isEmpty ? photo.name : "\(photo.name)\n\(status.title)")
            .task(id: photo.id) { // Keeps the old picture until the new one is there
                let new = await withCheckedContinuation { done in
                    Self.queue.addOperation { [photo, longestSide] in done.resume(returning: photo.thumbnail(longestSide: longestSide)) }
                }
                if !Task.isCancelled { image = new }
            }
    }
}

/// How the splat got closer to its photos.
private struct LossGraph: View {
    let losses: [(share: Double, loss: Double)]

    /// The first steps start so high that the rest would look flat.
    private var top: Double { (losses.dropFirst(min(5, losses.count - 1)).map(\.loss).max() ?? 1) * 1.15 }

    var body: some View {
        if losses.count > 1 {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Loss").font(.sectionTitle)
                    Spacer()
                    InfoButton(title: "Loss", text: "How far the splat still is from its photos. Lower is better. It jumps up on the way when training turns to larger pictures, which show more detail to learn, or adds and removes splats.")
                }
                Chart(losses, id: \.share) { LineMark(x: .value("Done", $0.share), y: .value("Loss", $0.loss)).foregroundStyle(.blue) }
                    .chartXScale(domain: 0...1).chartXAxis(.hidden).chartYScale(domain: 0...top).chartPlotStyle { $0.clipped() }
                    .chartYAxis { AxisMarks(values: .automatic(desiredCount: 3)) }
                    .frame(height: 90)
                    .accessibilityLabel("Loss while training")
            }
        }
    }
}

/// Explains a setting in a small window of its own.
private struct InfoButton: View {
    let title, text: String
    @State private var isShown = false

    var body: some View {
        Button("About \(title)", systemImage: "info.circle") { isShown = true }
            .labelStyle(.iconOnly).buttonStyle(.borderless).foregroundStyle(.secondary)
            .popover(isPresented: $isShown, arrowEdge: .leading) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(title).font(.headline)
                    Text(text).font(.callout).fixedSize(horizontal: false, vertical: true)
                }
                .padding(14).frame(width: 260, alignment: .leading)
            }
    }
}

private extension Font {
    /// Two sizes smaller than a headline
    static let sectionTitle = Font.subheadline.weight(.semibold)
}

private struct Sidebar: View {
    @Bindable var session: Session

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            switch session.phase {
            case .choosing: if let movies = session.movies { choosingClip(movies) } else { choosing }
            case .working: working
            case .finished: finished
            case .failed(let message): failed(message)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }


    @ViewBuilder private var choosing: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                choice("Preset", $session.preset, Preset.allCases, session.preset == nil ? "Your own mix of settings." : "Sets image size, matches, retries and steps.",
                       "Fast is for a quick look. Balanced suits most photos. Full uses every pixel, the most matches and the longest training: it takes several times as long, and the most memory.") { $0.rawValue }
                Divider()
                choice("Image Type / Lens", $session.lens, LensKind.allCases, session.lens.note,
                       "What took the pictures. Automatic reads the file, then looks at the picture. Choose Fisheye yourself for action cameras, which it can't always tell. Gossamer then works out exactly how the lens bends things.") { $0.title }.disabled(session.isReading)
                if session.hasMovies {
                    choice("Movie Frames", $session.frames, [nil, 100, 200, 400] as [Int?], session.frames == nil ? "Goes by how far the camera moves." : "Aims for \(session.frames!) sharp frames per movie.",
                           "How many frames to take of each movie, the sharpest ones, evenly along the camera's way. More can fill gaps, but finding the cameras takes longer. A short or still movie may give fewer. A 360° frame becomes six pictures, so there are 200 at most.") { $0.map { "\($0)" } ?? "Auto" }
                        .disabled(session.isReading)
                }
                imageSize
                choice("Pose Match Count", $session.matches, MatchCount.allCases, session.matches.note,
                       "To find where each picture was taken, Gossamer looks for the same details in several of them. This is how many it compares. More can help if pictures overlap little.") { $0.title }
                choice("Pose Retry", $session.retries, [0, 1, 2], session.retries == 0 ? "Pictures that don't fit at first are left out." : "Tries again to place pictures that don't fit at first.",
                       "Some pictures can't be tied to the rest at first. This is how often Gossamer tries again once it knows more. It takes no time if all of them fit.") { "\($0)" }
                steps("Auto takes 4 steps per picture, and at least 1,000, so that a large set gets as much attention as a small one. More brings out detail, but the time grows with it. With few pictures, more makes other views worse, so the slider stops before that.",
                      $session.stepsPerPhoto, usual: TrainingOptions.usualStepsPerPhoto)
                splatSettings
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        VStack(spacing: 8) {
            if session.photos.count < 50 { note("With fewer than 50 pictures, some may be left out, and parts may be missing or blurry.").padding(.bottom, 4) }
            wide("Make Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).controlSize(.large).keyboardShortcut(.defaultAction)
                .disabled(session.photos.count < 3 || session.isReading)
            note(Self.duration(session.estimate))
        }
    }

    private var imageSize: some View {
        choice("Image Size", $session.size, TrainingSize.allCases, session.size.note,
               "How large the pictures are that the splat learns from. Larger ones show finer detail, but take longer and need more memory. Finding the cameras does not depend on it.") { $0.rawValue }
    }

    /// `rest` goes on about how many there are.
    private func steps(_ rest: String, _ value: Binding<Double>, usual: Double) -> some View {
        amount("Training Steps", value, session.stepsRange, usual: usual, stepsNote, "How long the splat learns from the pictures. " + rest)
    }

    @ViewBuilder private var splatSettings: some View {
        choice("Color Detail (SH)", $session.degree, [0, 1, 2, 3], Self.degreeNote(session.degree),
               "How much a color may change with the direction you look from, as on shiny things. This is the degree of the spherical harmonics. Lower ones make smaller files.") { "\($0)" }
        amount("Splat Density", $session.density, 0...1, usual: 0.5, densityNote,
               "How many splats to make, compared with what the scene asks for. That is known once part of the training is done. Fewer go where they are needed most, and make a smaller file. More take longer and need more memory, and don't always look better.")
    }

    @ViewBuilder private func choosingClip(_ movies: MovieSet) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                moment("Start", $session.clipStart, 0...max(movies.length - 0.5, 0.1), "Or drag the yellow part below.",
                       "Where the moving splat begins, counted from when the last movie starts. The movies are lined up by \(movies.clock == .sound ? "their sound" : "timecode"), and share \(Self.seconds(movies.length)).")
                moment("Length", $session.clipLength, Session.clipLengths.lowerBound...min(max(movies.length, 1), Session.clipLengths.upperBound), "Of the \(Self.seconds(movies.length)) that all movies share.",
                       "How long the moving splat plays. All its frames are in memory while it trains, so time and memory grow with the length. 2 seconds are a good first try.")
                Divider()
                imageSize
                steps("Auto takes 12.5 steps per frame, which is 3,000 for 2 seconds of 4 cameras, and at least 1,000. More brings out detail, but the time grows with it.",
                      $session.stepsPerFrame, usual: MovieSettings.usualStepsPerFrame)
                splatSettings
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        let memory = session.clipMemory
        VStack(spacing: 8) {
            if movies.movies.count < 4 { note("With 4 or more movies, less will be missing or blurry.").padding(.bottom, 4) }
            if !memory.fits { Text("Needs \(memory.bytes.formatted(.byteCount(style: .memory))) for the frames, too much for this Mac. Choose a shorter length or a smaller image size.").font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true).padding(.bottom, 4) }
            wide("Make Moving Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).controlSize(.large).keyboardShortcut(.defaultAction).disabled(session.isReading || !memory.fits)
            note(Self.duration(session.estimate))
            Button("Make a Still Splat Instead") { session.useAsPhotos() }.buttonStyle(.link).font(.caption).disabled(session.isReading).help("Treats the movies as one walk around something that stands still")
        }
    }

    private static func seconds(_ value: Double) -> String { String(format: "%.1f seconds", value) }

    private func moment(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>, _ text: String, _ about: String) -> some View {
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

    private var stepsNote: String {
        let count = session.pictureCount
        guard count > 0 else { return "Depends on how many pictures there are." }
        let looks = Int(TrainingOptions.looks(steps: session.steps, photos: count).rounded())
        return "\(session.steps.formatted()) steps for \(session.movies == nil ? session.count(count) : "\(count.formatted()) frames"). Sees each \(looks == 1 ? "once" : "about \(looks) times")."
    }

    private var densityNote: String {
        let share = TrainingOptions.splatShare(density: session.density)
        // Splats that move also fade where few cameras ask for them, so there is no telling how many are left.
        if session.movies != nil, share != 1 { return share < 1 ? "Fewer splats than the scene asks for." : "More splats than the scene asks for, up to about twice as many." }
        return share == 1 ? "As many splats as the scene asks for." : "About \(share.formatted(.number.precision(.significantDigits(2))))× as many splats as the scene asks for."
    }

    private static func degreeNote(_ degree: Int) -> String {
        switch degree {
        case 0: "The same color from everywhere. Files are 73% smaller."
        case 1: "Soft changes with direction. Files are 58% smaller."
        case 2: "Clearer changes with direction. Files are 34% smaller."
        default: "The most shine and reflections."
        }
    }

    /// `text` is about the value that is chosen, `about` explains the setting on demand.
    private func choice<Value: Hashable>(_ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String) -> some View {
        choice(title, Binding<Value?>(get: { value.wrappedValue }, set: { if let new = $0 { value.wrappedValue = new } }), all, text, about, name: name)
    }

    private func choice<Value: Hashable>(_ title: String, _ value: Binding<Value?>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(title == "Preset" ? .headline : .sectionTitle)
                Spacer()
                InfoButton(title: title, text: about)
            }
            Picker(title, selection: value) { ForEach(all, id: \.self) { Text(name($0)).tag(Value?.some($0)) } }.pickerStyle(.segmented).labelsHidden().controlSize(.small)
            note(text)
        }
    }

    /// A slider whose steps feel alike: each multiplies what it stands for. It can't move if `range` is nil.
    private func amount(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>?, usual: Double, _ text: String, _ about: String) -> some View {
        let isLinear = range?.lowerBound == 0, bounds = range ?? 0...1
        func place(_ x: Double) -> Double { isLinear ? x : log(max(x, 1e-9) / bounds.lowerBound) / log(bounds.upperBound / bounds.lowerBound) }
        let place = Binding<Double>(get: { range == nil ? 0 : min(max(place(value.wrappedValue), 0), 1) }, set: { new in
            let rest = min(max(place(usual), 0), 1)
            value.wrappedValue = abs(new - rest) < 0.02 ? usual : isLinear ? (new * 100).rounded() / 100 : bounds.lowerBound * pow(bounds.upperBound / bounds.lowerBound, new)
        })
        return VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(.sectionTitle)
                Spacer()
                if value.wrappedValue == usual { Text("Auto").font(.caption).foregroundStyle(.secondary) } else {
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

    private func note(_ text: String) -> some View { Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }

    @ViewBuilder private var working: some View {
        Text("Making your splat").font(.title3.weight(.semibold))
        steps
        TimelineView(.periodic(from: session.began, by: 1)) { now in
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                row("Time so far", Duration.seconds(max(now.date.timeIntervalSince(session.began), 0)).formatted(.time(pattern: .minuteSecond)))
                if let progress = session.progress { row("Time left", Self.duration(progress.remaining)) }
                if session.splatCount > 0 { row("Splats", session.splatCount.formatted()) }
                if let last = session.losses.last { row("Loss", last.loss.formatted(.number.precision(.fractionLength(3)))) }
            }
            .font(.callout)
        }
        LossGraph(losses: session.losses)
        leftOut
        Spacer()
        if session.hasCameras { hint }
        wide("Cancel") { session.cancel() }.controlSize(.large).keyboardShortcut(.cancelAction)
    }

    @ViewBuilder private var finished: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Your splat is ready").font(.title3.weight(.semibold))
            Text("\(session.splatCount.formatted()) splats from \(session.count(session.photos.count - (session.leftOutCount)))").foregroundStyle(.secondary)
        }
        leftOut
        details
        LossGraph(losses: session.losses)
        Spacer()
        hint
        VStack(spacing: 8) {
            wide(session.isExporting ? "Exporting…" : session.isSaved ? "Export Again…" : "Export…") { session.export() }
                .buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction).disabled(session.isExporting)
            wide("Change Settings and Redo") { session.changeSettings() }.disabled(session.isExporting)
            wide("New Splat") { session.startOver() }.disabled(session.isExporting)
        }
        .controlSize(.large)
    }

    @ViewBuilder private func failed(_ message: String) -> some View {
        Label("No splat this time", systemImage: "exclamationmark.triangle").font(.title3.weight(.semibold))
        Text(message).fixedSize(horizontal: false, vertical: true)
        Spacer()
        VStack(spacing: 8) {
            wide(session.movies != nil ? "Back to Movies" : "Back to Photos") { session.changeSettings() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction)
            wide("New Splat") { session.startOver() }
        }
        .controlSize(.large)
    }

    private var steps: some View {
        VStack(alignment: .leading, spacing: 14) {
            let titles = session.movies != nil ? MovieStep.allCases.map(\.title) : SplatStep.allCases.map(\.title)
            ForEach(titles.indices, id: \.self) { step in
                let current = session.progress?.step ?? 0, isCurrent = step == current, isDone = step < current
                VStack(alignment: .leading, spacing: 5) {
                    Label(titles[step], systemImage: isDone ? "checkmark.circle.fill" : isCurrent ? "circle.dotted" : "circle")
                        .fontWeight(isCurrent ? .semibold : .regular).foregroundStyle(isCurrent || isDone ? .primary : .secondary)
                    if isCurrent { ProgressView(value: min(max(session.progress?.fraction ?? 0, 0), 1)).accessibilityLabel(titles[step]) }
                }
                .accessibilityElement(children: .combine)
                .accessibilityValue(isDone ? "Done" : isCurrent ? "In progress" : "Waiting")
            }
        }
    }

    @ViewBuilder private var leftOut: some View {
        if session.found != nil {
            let missing = session.leftOutCount, total = session.photos.count
            if missing == 0 {
                Label("All \(session.count(total)) used", systemImage: "checkmark.circle.fill").foregroundStyle(.secondary)
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    Label("\(session.count(missing)) of \(total.formatted()) left out", systemImage: "xmark.circle.fill").foregroundStyle(.red)
                    if missing * 5 > total {
                        Text("Parts of the scene may be missing. More photos with smaller steps in between would help.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    if !session.showsProblems { Button("Show Which and Why") { session.showsProblems = true; session.select(session.problems.first) } }
                }
            }
        }
    }

    @ViewBuilder private var details: some View {
        if let found = session.found {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                if let match = session.photoMatch {
                    row("Photo match", String(format: "%.1f dB", match))
                        .help("How close the splat comes to the photos it learned from (PSNR). Higher is closer. Compare it only between splats of the same photos: with more photos to satisfy it can drop, though the splat got better.")
                }
                if let loss = session.finalLoss {
                    row("Final loss", loss.formatted(.number.precision(.fractionLength(3)))).help("What training made as small as it could: how far the splat is from its photos. Lower is closer. Compare it only between splats of the same photos and image size.")
                }
                row("Camera fit", (found.medianError < 0.5 ? "Very good" : found.medianError < 1 ? "Good" : "Rough") + String(format: ", %.1f px off", found.medianError))
                row("Lens correction", found.largestCorrection > 0 ? String(format: "Up to %.1f%% of width", found.largestCorrection * 100) : "Not needed")
                row("Exposure differences", found.largestColorChange > 0.02 ? "Up to \(Int((found.largestColorChange * 100).rounded()))%" : "None")
                row("Time", Duration.seconds(session.duration).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))
            }
            .font(.callout)
        }
    }

    private func row(_ name: String, _ value: String) -> some View { GridRow { Text(name).foregroundStyle(.secondary); Text(value).monospacedDigit() } }

    private var hint: some View { Text("Click a \(session.movies != nil ? "movie" : "photo") or camera to look through it. Drag to turn, pinch to zoom, scroll with two fingers to move.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View { Button(action: action) { Text(title).frame(maxWidth: .infinity) } }

    /// Rounded as much as an estimate deserves.
    private static func duration(_ seconds: Double) -> String {
        if seconds < 10 { return "A few seconds" }
        if seconds < 55 { return "About \(Int((seconds / 5).rounded(.up)) * 5) seconds" }
        let minutes = (seconds / 30).rounded() / 2
        return minutes == 1 ? "About 1 minute" : "About \(minutes.formatted()) minutes"
    }
}

/// "3 files can't be read", with their names on demand.
private struct UnreadableButton: View {
    let names: [String]
    @State private var isShown = false

    var body: some View {
        Button("\(names.count.formatted()) \(names.count == 1 ? "file" : "files") can't be read", systemImage: "exclamationmark.triangle.fill") { isShown = true }
            .buttonStyle(.borderless).foregroundStyle(.orange)
            .popover(isPresented: $isShown) {
                ScrollView { Text(names.joined(separator: "\n")).font(.callout).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(14) }
                    .frame(width: 260).frame(maxHeight: 200)
            }
    }
}

private extension MovieStep {
    var title: String { switch self { case .findingCameras: "Finding cameras"; case .preparing: "Reading frames"; case .training: "Training" } }
}

private extension SplatStep {
    var title: String { switch self { case .findingCameras: "Finding cameras"; case .placingPhotos: "Placing photos"; case .training: "Training" } }
}
