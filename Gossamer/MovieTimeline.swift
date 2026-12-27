import AVFoundation
import GossamerCore
import SwiftUI

/// Where the pointer is over the movies. On its own, as it changes all the time.
@MainActor @Observable final class Skimmer {
    /// Which movie the pointer is on, and the moment in seconds since the last movie starts. Nil when it is elsewhere.
    var place: (movie: Int, moment: Double, x: Double)?
}

/// Small pictures of one movie. Keeps the movie open, and those pictures that were made.
@MainActor @Observable final class MovieFrames {
    /// The frame at the pointer
    private(set) var current: CGImage?

    private let strip: AVAssetImageGenerator, single: AVAssetImageGenerator, start: Double, length: Double
    private let made = NSCache<NSNumber, CGImage>()
    @ObservationIgnored private var wanted: Double?
    @ObservationIgnored private var isBusy = false

    /// `start` is how far into the movie moment 0 is.
    init(_ url: URL, start: Double, length: Double) {
        (self.start, self.length) = (start, length)
        let asset = AVURLAsset(url: url)
        func generator(_ side: Double) -> AVAssetImageGenerator {
            let new = AVAssetImageGenerator(asset: asset)
            (new.appliesPreferredTrackTransform, new.dynamicRangePolicy, new.maximumSize) = (true, .forceSDR, CGSize(width: side, height: side))
            return new
        }
        (strip, single) = (generator(240), generator(900))
        made.countLimit = 1500
    }

    private func time(_ moment: Double) -> CMTime { CMTime(seconds: min(max(moment + start, 0), max(length - 0.05, 0)), preferredTimescale: 600_000) }

    func known(_ moment: Double) -> CGImage? { made.object(forKey: moment as NSNumber) }

    /// A picture from close to `moment`, at most `slack` seconds away.
    func picture(_ moment: Double, slack: Double) async -> CGImage? {
        if let known = known(moment) { return known }
        let tolerance = CMTime(seconds: slack, preferredTimescale: 600_000)
        (strip.requestedTimeToleranceBefore, strip.requestedTimeToleranceAfter) = (tolerance, tolerance)
        nonisolated(unsafe) let generator = strip // It may be used from anywhere
        guard let image = try? await generator.image(at: time(moment)).image else { return nil }
        made.setObject(image, forKey: moment as NSNumber)
        return image
    }

    /// Makes `current` the frame at `moment`. Leaves out moments that were passed while the last one was read.
    func show(_ moment: Double) {
        wanted = moment
        guard !isBusy else { return }
        isBusy = true
        (single.requestedTimeToleranceBefore, single.requestedTimeToleranceAfter) = (.zero, .zero)
        nonisolated(unsafe) let generator = single
        Task {
            while let next = wanted {
                wanted = nil
                if let image = try? await generator.image(at: time(next)).image { current = image }
            }
            isBusy = false
        }
    }
}

/// All movies below each other on one track, lined up in time.
struct MovieTimeline: View {
    @Bindable var session: Session
    let movies: MovieSet, skimmer: Skimmer
    let frames: [MovieFrames]

    /// 0 shows everything, 1 is close enough to see single frames.
    @State private var zoom = 0.0
    @State private var zoomBefore: Double?
    @State private var position = ScrollPosition(edge: .leading)
    @State private var offset = 0.0
    /// The part to use as it was when a drag began
    @State private var held: (start: Double, length: Double)?

    private static let names = 150.0, ruler = 22.0, gap = 4.0, closest = 900.0, space = "movies"
    private static let accent = Color.yellow

    /// Moments at which the first movie starts and the last one ends.
    private var bounds: ClosedRange<Double> { -movies.starts.max()!...zip(movies.lengths, movies.starts).map { $0 - $1 }.max()! }
    private var isChoosing: Bool { if case .choosing = session.phase { !session.isReading } else { false } }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            GeometryReader { area in
                let count = Double(movies.movies.count), width = max(area.size.width - Self.names, 50)
                let height = min(max((area.size.height - Self.ruler - 8) / count - Self.gap, 44), 130), scale = scale(width)
                ScrollView(.vertical) {
                    HStack(alignment: .top, spacing: 0) {
                        VStack(spacing: Self.gap) {
                            Color.clear.frame(height: Self.ruler - Self.gap)
                            ForEach(movies.movies.indices, id: \.self) { i in name(i, height) }
                        }
                        .frame(width: Self.names)
                        tracks(width, height, scale).frame(width: width)
                    }
                    .padding(.bottom, 8)
                }
                .scrollBounceBehavior(.basedOnSize)
                .onChange(of: zoom) { before, _ in
                    // What is in the middle stays there.
                    let old = self.scale(width, before), middle = (offset + width / 2) / old
                    position.scrollTo(x: max(middle * scale - width / 2, 0))
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .task(id: session.clipStart) { if skimmer.place == nil { rest() } }
    }

    /// Points per second
    private func scale(_ width: Double, _ zoom: Double? = nil) -> Double {
        let all = (width - 8) / max(bounds.upperBound - bounds.lowerBound, 0.1)
        return all * pow(max(Self.closest / all, 1), zoom ?? self.zoom)
    }

    /// Without a pointer, the names show where the chosen part starts.
    private func rest() { for one in frames { one.show(session.clipStart) } }

    // MARK: Parts

    private var header: some View {
        HStack(spacing: 12) {
            if case .choosing = session.phase { AddRemoveButtons(session: session) }
            Spacer()
            if session.isReading { ReadingBar(session: session) }
            if isChoosing { Text("Drag the yellow part, or press I and O to set where it starts and ends").foregroundStyle(.tertiary).lineLimit(1) }
            if isChoosing {
                // Like in editors, at the pointer.
                Button("") { if let place = skimmer.place { choose(start: place.moment, end: session.clipStart + session.clipLength) } }.keyboardShortcut("i", modifiers: []).frame(width: 0).opacity(0).accessibilityHidden(true)
                Button("") { if let place = skimmer.place { choose(start: session.clipStart, end: place.moment, keepsStart: true) } }.keyboardShortcut("o", modifiers: []).frame(width: 0).opacity(0).accessibilityHidden(true)
            }
            HStack(spacing: 6) {
                Image(systemName: "minus.magnifyingglass")
                Slider(value: $zoom, in: 0...1).labelsHidden().controlSize(.small).frame(width: 130).accessibilityLabel("Zoom")
                Image(systemName: "plus.magnifyingglass")
            }
            .foregroundStyle(.secondary).help("Zoom in time. Pinching works too.")
            Text(session.count(movies.movies.count)).foregroundStyle(.secondary).monospacedDigit()
        }
        .frame(minHeight: 22)
        .font(.callout).padding(.horizontal, 12).padding(.vertical, 7)
    }

    private func name(_ i: Int, _ height: Double) -> some View {
        let status = session.status(i), isSelected = session.selection == i
        return Button { session.select(i) } label: {
            CurrentFrame(frames: frames[i])
                .frame(width: Self.names - 12, height: height)
                .clipShape(RoundedRectangle(cornerRadius: 5))
                .overlay(alignment: .bottomLeading) {
                    let photo = session.photos.indices.contains(i) ? session.photos[i] : nil
                    (Text(photo?.capture == nil ? "" : "\(Image(systemName: CaptureLabel.symbol)) ") + Text(photo.map(session.name) ?? "")).font(.caption2).lineLimit(1).truncationMode(.head)
                        .padding(.horizontal, 5).padding(.vertical, 1).background(.regularMaterial, in: Capsule()).padding(3)
                }
                .overlay(alignment: .topTrailing) {
                    if let symbol = status.symbol { Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(.system(size: 13)).padding(4).shadow(radius: 1) }
                }
                .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(isSelected ? .blue : status.symbol != nil ? status.color : .clear, lineWidth: isSelected ? 3 : 1) }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Movie \(i + 1)").accessibilityValue(status.title)
        .help(status.title.isEmpty ? movies.movies[i].path : "\(movies.movies[i].path)\n\(status.title)")
    }

    private func tracks(_ width: Double, _ height: Double, _ scale: Double) -> some View {
        let first = bounds.lowerBound, whole = (bounds.upperBound - first) * scale + 8, rows = Double(movies.movies.count) * (height + Self.gap)
        func x(_ moment: Double) -> Double { (moment - first) * scale + 4 }
        return ScrollView(.horizontal) {
            ZStack(alignment: .topLeading) {
                Ruler(first: first, scale: scale, visible: offset...offset + width).frame(width: whole, height: Self.ruler)
                ForEach(movies.movies.indices, id: \.self) { i in
                    Filmstrip(frames: frames[i], length: movies.lengths[i], start: movies.starts[i], scale: scale, height: height, visible: offset - x(-movies.starts[i])...offset + width - x(-movies.starts[i]))
                        .offset(x: x(-movies.starts[i]), y: Self.ruler + Double(i) * (height + Self.gap))
                }
                // What not all movies show can't be used.
                shade(4, x(0)).frame(height: rows).offset(y: Self.ruler)
                shade(x(movies.length), whole).frame(height: rows).offset(y: Self.ruler)
                // Before the part that is chosen, so that its handles are on top
                Color.clear.contentShape(Rectangle()).frame(width: whole, height: Self.ruler + rows).gesture(seeking(first, scale))
                chosen(x, rows, scale)
                Playhead(session: session, height: Self.ruler + rows, x: x)
                SkimLine(skimmer: skimmer, height: Self.ruler + rows, x: x)
            }
            .frame(width: whole, height: Self.ruler + rows, alignment: .topLeading)
            .coordinateSpace(.named(Self.space))
            .onContinuousHover(coordinateSpace: .named(Self.space)) { hover in
                switch hover {
                case .active(let at):
                    let moment = min(max((at.x - 4) / scale + first, bounds.lowerBound), bounds.upperBound)
                    let row = min(max(Int((at.y - Self.ruler) / (height + Self.gap)), 0), movies.movies.count - 1)
                    skimmer.place = (row, moment, at.x - offset + Self.names)
                    for one in frames { one.show(moment) }
                case .ended:
                    skimmer.place = nil
                    rest()
                }
            }
        }
        .scrollPosition($position)
        .onScrollGeometryChange(for: Double.self) { $0.contentOffset.x } action: { _, new in offset = new }
        .simultaneousGesture(MagnifyGesture().onChanged { pinch in
            let from = zoomBefore ?? zoom, all = self.scale(width, 0), range = Foundation.log(max(Self.closest / all, 1.01))
            zoomBefore = from
            zoom = min(max(from + Foundation.log(Double(pinch.magnification)) / range, 0), 1)
        }.onEnded { _ in zoomBefore = nil })
    }

    private func shade(_ from: Double, _ to: Double) -> some View {
        Rectangle().fill(Color(nsColor: .windowBackgroundColor).opacity(0.72)).frame(width: max(to - from, 0)).offset(x: from).allowsHitTesting(false)
    }

    // MARK: The part to use

    private func chosen(_ x: (Double) -> Double, _ rows: Double, _ scale: Double) -> some View {
        let from = x(session.clipStart), width = max(session.playLength * scale, 2), color = isChoosing ? Self.accent : .secondary
        return ZStack(alignment: .topLeading) {
            UnevenRoundedRectangle(topLeadingRadius: 4, topTrailingRadius: 4).fill(color.opacity(0.85)).frame(width: width, height: Self.ruler - 6).offset(y: 4)
                .overlay { if width > 60 { Text(String(format: "%.1f s", session.playLength)).font(.caption2.weight(.semibold)).monospacedDigit().foregroundStyle(.black).offset(y: 4) } }
                .contentShape(Rectangle())
                .gesture(dragging(scale) { held, by in choose(start: held.start + by, end: held.start + by + held.length, moves: true) })
                .help("Drag to move the part to use")
            RoundedRectangle(cornerRadius: 4).strokeBorder(color, lineWidth: 2).frame(width: width, height: rows).offset(y: Self.ruler - 2).allowsHitTesting(false)
            handle(color, rows).offset(x: -7).gesture(dragging(scale) { held, by in choose(start: held.start + by, end: held.start + held.length) })
            handle(color, rows).offset(x: width - 5).gesture(dragging(scale) { held, by in choose(start: held.start, end: held.start + held.length + by, keepsStart: true) })
        }
        .offset(x: from)
        .allowsHitTesting(isChoosing)
    }

    private func handle(_ color: Color, _ rows: Double) -> some View {
        Capsule().fill(color).frame(width: 5, height: 28).frame(width: 12, height: rows).contentShape(Rectangle()).offset(y: Self.ruler - 2)
            .onHover { $0 ? NSCursor.resizeLeftRight.push() : NSCursor.pop() }
    }

    private func dragging(_ scale: Double, _ change: @escaping ((start: Double, length: Double), Double) -> Void) -> some Gesture {
        DragGesture(minimumDistance: 1, coordinateSpace: .named(Self.space)).onChanged { drag in
            let from = held ?? (session.clipStart, session.playLength)
            held = from
            change(from, drag.translation.width / scale)
        }.onEnded { _ in held = nil }
    }

    /// Sets the part to use, within what all movies show and what is a possible length.
    private func choose(start: Double, end: Double, keepsStart: Bool = false, moves: Bool = false) {
        guard isChoosing else { return }
        let shortest = min(Session.clipLengths.lowerBound, movies.length), longest = min(Session.clipLengths.upperBound, movies.length)
        var length = min(max(end - start, shortest), longest), from = start
        if moves { from = min(max(start, 0), movies.length - length) }
        else if keepsStart { length = max(min(length, movies.length - start), shortest) }
        else {
            // The end stays, unless there is no room before it.
            from = min(max(start, 0), movies.length - shortest)
            length = end > from ? min(max(end - from, shortest), longest) : min(2, movies.length - from)
        }
        (session.clipLength, session.clipStart) = (length, max(from, 0))
    }

    /// In a splat that is done, a click goes to that moment.
    private func seeking(_ first: Double, _ scale: Double) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .named(Self.space)).onChanged { drag in
            guard session.hasClip else { return }
            session.viewport.seek(min(max((drag.location.x - 4) / scale + first - session.clipStart, 0), session.playLength))
        }
    }
}

/// The frame at the pointer, large and next to it, as in a loupe.
struct Loupe: View {
    let skimmer: Skimmer, frames: [MovieFrames]
    let width: Double

    var body: some View {
        if let place = skimmer.place, frames.indices.contains(place.movie), let image = frames[place.movie].current {
            let side = min(400, width * 0.6), shape = Double(image.width) / Double(image.height), size = CGSize(width: min(side, side * 0.75 * shape), height: min(side / shape, side * 0.75))
            Image(decorative: image, scale: 1).resizable().frame(width: size.width, height: size.height)
                .overlay(alignment: .bottomTrailing) {
                    Text(String(format: "%.2f s", place.moment)).font(.caption).monospacedDigit().padding(.horizontal, 6).padding(.vertical, 2).background(.regularMaterial, in: Capsule()).padding(6)
                }
                .clipShape(RoundedRectangle(cornerRadius: 8)).overlay { RoundedRectangle(cornerRadius: 8).strokeBorder(.white.opacity(0.35)) }.shadow(radius: 10)
                .offset(x: min(max(place.x - size.width / 2, 8), max(width - size.width - 8, 8)), y: -8)
                .allowsHitTesting(false).accessibilityHidden(true)
        }
    }
}

private struct CurrentFrame: View {
    let frames: MovieFrames

    var body: some View { Color.black.overlay { if let image = frames.current { Image(decorative: image, scale: 1).resizable().scaledToFill() } } }
}

/// One movie from its start to its end. Only has pictures where it can be seen.
private struct Filmstrip: View {
    let frames: MovieFrames
    let length: Double, start: Double, scale: Double, height: Double
    /// In points from its start
    let visible: ClosedRange<Double>

    var body: some View {
        let whole = length * scale, tile = height * 16 / 9, count = Int((whole / tile).rounded(.up))
        // Pictures are of rounded moments, so that zooming can use many of them again.
        let step = Foundation.pow(2, floor(Foundation.log2(tile / scale))), first = min(max(Int(visible.lowerBound / tile) - 1, 0), count), last = min(max(Int(visible.upperBound / tile) + 2, first), count)
        ZStack(alignment: .topLeading) {
            Color.secondary.opacity(0.15)
            ForEach(first..<last, id: \.self) { k in
                Tile(frames: frames, moment: ((Double(k) * tile / scale) / step).rounded(.down) * step - start, slack: step / 2)
                    .frame(width: tile, height: height).clipped().offset(x: Double(k) * tile)
            }
        }
        .frame(width: whole, height: height, alignment: .topLeading)
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .allowsHitTesting(false)
    }

    private struct Tile: View {
        let frames: MovieFrames
        let moment: Double, slack: Double
        @State private var image: CGImage?

        var body: some View {
            Color.clear
                .overlay { if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() } }
                .overlay(alignment: .trailing) { Color.black.opacity(0.35).frame(width: 0.5) }
                .task(id: moment) { // Keeps the old picture until the new one is there
                    if let known = frames.known(moment) { image = known; return }
                    try? await Task.sleep(for: .milliseconds(60)) // While zooming or scrolling fast, most aren't needed.
                    guard !Task.isCancelled, let new = await frames.picture(moment, slack: slack), !Task.isCancelled else { return }
                    image = new
                }
        }
    }
}

/// Seconds since the last movie starts
private struct Ruler: View {
    let first: Double, scale: Double
    let visible: ClosedRange<Double>

    var body: some View {
        Canvas { context, size in
            let steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 300, 600, 1800, 3600], step = steps.first { $0 * scale >= 64 } ?? 7200
            var k = Int(((visible.lowerBound - 80) / scale + first) / step) - 1
            while true {
                let moment = Double(k) * step, x = (moment - first) * scale + 4
                k += 1
                if x > min(visible.upperBound + 80, size.width) { break }
                guard moment >= first - 1e-6 else { continue }
                context.fill(Path(CGRect(x: x, y: size.height - 7, width: 1, height: 7)), with: .color(.secondary))
                let text = abs(moment) < 60 ? String(format: step < 1 ? "%.1f" : "%.0f", moment) : String(format: "%d:%02d", Int(moment) / 60, abs(Int(moment)) % 60)
                context.draw(Text(text).font(.caption2).monospacedDigit().foregroundStyle(.secondary), at: CGPoint(x: x + 3, y: size.height - 13), anchor: .leading)
            }
        }
        .allowsHitTesting(false)
    }
}

private struct SkimLine: View {
    let skimmer: Skimmer
    let height: Double
    let x: (Double) -> Double

    var body: some View { if let place = skimmer.place { Rectangle().fill(.red).frame(width: 1, height: height).offset(x: x(place.moment)).allowsHitTesting(false) } }
}

/// Where the moving splat is right now
private struct Playhead: View {
    let session: Session
    let height: Double
    let x: (Double) -> Double

    var body: some View {
        if session.hasClip {
            TimelineView(.animation(minimumInterval: 1 / 30, paused: !session.isPlaying)) { _ in
                Rectangle().fill(.white).frame(width: 2, height: height).shadow(radius: 1).offset(x: x(session.clipStart + session.viewport.moment)).allowsHitTesting(false)
            }
        }
    }
}
