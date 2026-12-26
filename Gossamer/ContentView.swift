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
                if !session.unreadable.isEmpty { Text("Gossamer can't read \(session.unreadable.formatted(.list(type: .and).locale(Locale(identifier: "en")))). The file may be damaged.").foregroundStyle(.red) }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// The scene above, its photos below, and what to do on the right.
private struct MainScreen: View {
    let session: Session

    var body: some View {
        HStack(spacing: 0) {
            VSplitView {
                SceneArea(session: session).frame(maxWidth: .infinity, minHeight: 200, idealHeight: 560, maxHeight: .infinity)
                PhotoArea(session: session).frame(maxWidth: .infinity, minHeight: 150, idealHeight: 270, maxHeight: .infinity)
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
            Thumbnail(photo: photo, status: .waiting, isSelected: false, longestSide: 640).id(photo.id)
            if let symbol = status.symbol {
                Label(status.title, systemImage: symbol).font(.callout.weight(.semibold)).foregroundStyle(status.color)
            }
            if let advice = session.movies != nil && status == .doubtful(.fewPoints) ? Self.movieAdvice : status.advice { Text(advice).font(.callout).fixedSize(horizontal: false, vertical: true) }
            if let shot {
                let change = simd_reduce_max(simd_max(shot.gain, 1 / shot.gain)) - 1
                Text("Held in place by \(shot.support.formatted()) \(session.movies != nil ? "matches" : "points")" + (session.matchesColors && change > 0.02 ? ", colors evened out by up to \(Int((change * 100).rounded()))%" : ""))
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10).frame(width: 250).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}

private extension PhotoCard {
    static let movieAdvice = "It has little in common with the other movies, so its camera may be in the wrong place, which blurs the splat. Put the cameras closer together, and let each see the floor and the same things in the room."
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

private extension PhotoStatus {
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

/// All photos in the order they were taken, marked by what became of them.
private struct PhotoArea: View {
    @Bindable var session: Session

    var body: some View {
        let problems = session.problems, shown = session.showsProblems ? problems : Array(session.photos.indices)
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Picker("Show", selection: $session.showsProblems) {
                    Text("All \(session.photos.count.formatted())").tag(false)
                    Text("Needs Attention \(problems.count.formatted())").tag(true)
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize().disabled(problems.isEmpty && !session.showsProblems)
                Spacer()
                if session.found != nil {
                    tally(.used, session.statuses.count { $0 == .used }, "used")
                    tally(.doubtful(.fewPoints), session.statuses.count { if case .doubtful = $0 { true } else { false } }, "used with doubts")
                    tally(.leftOut(.unclear), session.leftOutCount, "left out")
                }
            }
            .font(.callout).padding(.horizontal, 12).padding(.vertical, 7)
            Divider()
            ScrollViewReader { reader in
                ScrollView {
                    let widths = session.movies != nil ? (180.0, 320.0) : (96, 140)
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: widths.0, maximum: widths.1), spacing: 6)], spacing: 6) {
                        ForEach(shown, id: \.self) { i in
                            let photo = session.photos[i]
                            Button { session.select(i) } label: { Thumbnail(photo: photo, status: session.status(i), isSelected: session.selection == i, name: session.movies != nil ? session.name(of: photo) : nil) }
                                .buttonStyle(.plain).id(i)
                        }
                    }
                    .padding(10)
                }
                .onChange(of: session.selection) { _, i in if let i { withAnimation { reader.scrollTo(i) } } }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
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
    /// Written on the picture, if there is one.
    var name: String?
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
            .aspectRatio(4 / 3, contentMode: .fit)
            .overlay { if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() } }
            .opacity(isLeftOut ? 0.45 : 1)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay {
                if isSelected { RoundedRectangle(cornerRadius: 6).strokeBorder(.blue, lineWidth: 3) }
                else if status.symbol != nil { RoundedRectangle(cornerRadius: 6).strokeBorder(status.color, lineWidth: status.needsAttention ? 2 : 1) }
            }
            .overlay(alignment: .bottomLeading) {
                if let name { Text(name).font(.caption).lineLimit(1).truncationMode(.head).padding(.horizontal, 6).padding(.vertical, 2).background(.regularMaterial, in: Capsule()).padding(5).padding(.trailing, 22) }
            }
            .overlay(alignment: .bottomTrailing) {
                if let symbol = status.symbol { Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13)).padding(5).shadow(radius: 1) }
            }
            .contentShape(Rectangle())
            .accessibilityLabel(name ?? photo.name)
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
        VStack(alignment: .leading, spacing: 4) {
            Text(session.count(session.photos.count)).font(.title2.weight(.semibold))
            NameList(title: "can't be read", names: session.unreadable)
            if session.isReading { ReadingProgress(session: session).padding(.top, 8) }
        }
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                choice("Image Size", $session.size, TrainingSize.allCases, session.size.note) { $0.rawValue }
                choice("Pose Match Count", $session.matches, MatchCount.allCases, session.matches.note) { $0.title }
                choice("Pose Retry", $session.retries, [0, 1, 2], session.retries == 0 ? "Photos that don't fit at first are left out." : "Tries again to place photos that don't fit at first.") { "\($0)" }
                VStack(alignment: .leading, spacing: 4) {
                    Toggle("Match Color", isOn: $session.matchesColors).font(.headline)
                    note("Evens out exposure and white balance between photos.")
                }
                if session.photos.count < 50 { note("With fewer than 50, some may be left out, and parts may be missing or blurry.") }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        Text(Self.duration(session.estimate)).foregroundStyle(.secondary)
        VStack(spacing: 8) {
            wide("Make Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction).disabled(session.photos.count < 3 || session.isReading)
            wide("Add Photos or Movie…") { session.choosePhotos() }.disabled(session.isReading)
            wide("Remove All") { session.startOver() }.disabled(session.isReading)
        }
        .controlSize(.large)
    }

    @ViewBuilder private func choosingClip(_ movies: MovieSet) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(session.count(movies.movies.count)).font(.title2.weight(.semibold))
            note("Lined up by \(movies.clock == .sound ? "their sound" : "timecode"). They share \(Self.seconds(movies.length)).")
            if session.isReading { ReadingProgress(session: session).padding(.top, 8) }
        }
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                slider("Start", $session.clipStart, 0...max(movies.length - 0.5, 0.1), "The pictures below show this moment.")
                slider("Length", $session.clipLength, Session.clipLengths.lowerBound...min(max(movies.length, 1), Session.clipLengths.upperBound), "Longer takes more memory and time.")
                choice("Image Size", $session.size, TrainingSize.allCases, session.size.note) { $0.rawValue }
                VStack(alignment: .leading, spacing: 4) {
                    Toggle("Match Color", isOn: $session.matchesColors).font(.headline)
                    note("Evens out exposure and white balance between cameras.")
                }
                if movies.movies.count < 4 { note("With 4 or more movies, less will be missing or blurry.") }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        let memory = session.clipMemory
        VStack(alignment: .leading, spacing: 4) {
            Text(Self.duration(session.estimate)).foregroundStyle(.secondary)
            if !memory.fits { Text("Needs \(memory.bytes.formatted(.byteCount(style: .memory))) for the frames, too much for this Mac. Choose a shorter length or a smaller image size.").font(.callout).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
        }
        VStack(spacing: 8) {
            wide("Make Moving Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction).disabled(session.isReading || !memory.fits)
            wide("Add Movies…") { session.choosePhotos() }.disabled(session.isReading)
            wide("Make a Still Splat Instead") { session.useAsPhotos() }.disabled(session.isReading)
            wide("Remove All") { session.startOver() }.disabled(session.isReading)
        }
        .controlSize(.large)
    }

    private static func seconds(_ value: Double) -> String { String(format: "%.1f seconds", value) }

    private func slider(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack { Text(title).font(.headline); Spacer(); Text(Self.seconds(value.wrappedValue)).monospacedDigit().foregroundStyle(.secondary) }
            Slider(value: value, in: range).labelsHidden().accessibilityLabel(title)
            note(text)
        }
    }

    private func choice<Value: Hashable>(_ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, name: @escaping (Value) -> String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            Picker(title, selection: value) { ForEach(all, id: \.self) { Text(name($0)).tag($0) } }.pickerStyle(.segmented).labelsHidden()
            note(text)
        }
    }

    private func note(_ text: String) -> some View { Text(text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }

    @ViewBuilder private var working: some View {
        Text("Making your splat").font(.title2.weight(.semibold))
        steps
        if let progress = session.progress { Text("\(Self.duration(progress.remaining)) left").foregroundStyle(.secondary).monospacedDigit() }
        if session.splatCount > 0 { Text("\(session.splatCount.formatted()) splats").foregroundStyle(.secondary).monospacedDigit() }
        leftOut
        Spacer()
        if session.hasCameras { hint }
        wide("Cancel") { session.cancel() }.controlSize(.large).keyboardShortcut(.cancelAction)
    }

    @ViewBuilder private var finished: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Your splat is ready").font(.title2.weight(.semibold))
            Text("\(session.splatCount.formatted()) splats from \(session.count(session.photos.count - (session.leftOutCount)))").foregroundStyle(.secondary)
        }
        leftOut
        details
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
        Label("No splat this time", systemImage: "exclamationmark.triangle").font(.title2.weight(.semibold))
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
                row("Camera fit", (found.medianError < 0.5 ? "Very good" : found.medianError < 1 ? "Good" : "Rough") + String(format: ", %.1f px off", found.medianError))
                row("Lens correction", found.largestCorrection > 0 ? String(format: "Up to %.1f%% of width", found.largestCorrection * 100) : "Not needed")
                row("Color matching", !session.matchesColors ? "Off" : found.largestColorChange > 0.02 ? "Up to \(Int((found.largestColorChange * 100).rounded()))%" : "Not needed")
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
private struct NameList: View {
    let title: String
    let names: [String]

    var body: some View {
        if !names.isEmpty {
            DisclosureGroup {
                ScrollView { Text(names.joined(separator: "\n")).font(.callout).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }.frame(maxHeight: 120)
            } label: {
                Text("\(names.count) \(names.count == 1 ? "file" : "files") \(title)").font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            .foregroundStyle(.secondary)
        }
    }
}

private extension MovieStep {
    var title: String { switch self { case .findingCameras: "Finding cameras"; case .preparing: "Reading frames"; case .training: "Training" } }
}

private extension SplatStep {
    var title: String { switch self { case .findingCameras: "Finding cameras"; case .placingPhotos: "Placing photos"; case .training: "Training" } }
}
