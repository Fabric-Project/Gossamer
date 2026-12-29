import AVFoundation
import GossamerCore
import SwiftUI

/// All movies below each other on one track, lined up in time.
struct MovieTimeline: View
{
    @Bindable var session: Session
    let movies: MovieSet, skimmer: Skimmer
    /// One for each row: the movies, and below those with LiDAR what that measured
    let frames: [MovieFrames]

    /// 0 shows everything, 1 is close enough to see single frames.
    @State private var zoom = 0.0
    @State private var zoomBefore: Double?
    @State private var position = ScrollPosition(edge: .leading)
    @State private var offset = 0.0
    /// The part to use as it was when a drag began. Forgotten when that ends, even if it is cut short.
    @GestureState private var held: (start: Double, length: Double)?

    private static let names = 228.0, closest = 900.0, space = "movies"
    private static let accent = Color.yellow

    /// Moments at which the first movie starts and the last one ends.
    private var bounds: ClosedRange<Double> { -movies.starts.max()!...zip(movies.lengths, movies.starts).map { $0 - $1 }.max()! }
    private var isChoosing: Bool { if case .choosing = session.phase { !session.isReading } else { false } }

    var body: some View
    {
        VStack(spacing: 0) {
            header
            Divider()
            GeometryReader { area in
                let width = max(area.size.width - Self.names, 50)
                let layout = TrackLayout(frames.map { movies.movies[$0.movie] }, room: area.size.height)
                let scale = scale(width)
                ScrollView(.vertical) {
                    HStack(alignment: .top, spacing: 0) {
                        names(layout).frame(width: Self.names)
                        tracks(width, layout, scale).frame(width: width)
                    }
                    .background(alignment: .topLeading) { frames(layout) }
                }
                .background(Color.mediaBackground)
                .scrollBounceBehavior(.basedOnSize)
                .onChange(of: zoom) { before, _ in
                    // What is in the middle stays there.
                    let old = self.scale(width, before)
                    let middle = (offset + width / 2) / old
                    position.scrollTo(x: max(middle * scale - width / 2, 0))
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .task(id: movies.starts + [session.clipStart]) { if skimmer.place == nil { rest() } }
    }

    /// Points per second
    private func scale(_ width: Double, _ zoom: Double? = nil) -> Double
    {
        let all = (width - 8) / max(bounds.upperBound - bounds.lowerBound, 0.1)
        return all * pow(max(Self.closest / all, 1), zoom ?? self.zoom)
    }

    /// Without a pointer, the names show where the chosen part starts.
    private func rest()
    {
        for one in frames
        {
            one.show(session.clipStart)
        }
    }

    // MARK: Parts

    private var header: some View
    {
        HStack(spacing: 12) {
            Spacer()
            if isChoosing, let selected = session.selection, movies.nudges.indices.contains(selected)
            {
                Nudger(session: session, movies: movies, movie: selected)
            }
            else if isChoosing
            {
                Text("Drag the yellow part, or press I and O to set where it starts and ends").foregroundStyle(.tertiary).lineLimit(1)
            }
            if isChoosing
            {
                // Like in editors, at the pointer.
                Button("") { if let place = skimmer.place { choose(start: place.moment, end: session.clipStart + session.clipLength) } }
                    .keyboardShortcut("i", modifiers: []).frame(width: 0).opacity(0).accessibilityHidden(true)
                Button("") { if let place = skimmer.place { choose(start: session.clipStart, end: place.moment, keepsStart: true) } }
                    .keyboardShortcut("o", modifiers: []).frame(width: 0).opacity(0).accessibilityHidden(true)
            }
            HStack(spacing: 6) {
                Image(systemName: "minus.magnifyingglass")
                Slider(value: $zoom, in: 0...1).labelsHidden().controlSize(.small).frame(width: 130).accessibilityLabel("Zoom")
                Image(systemName: "plus.magnifyingglass")
            }
            .foregroundStyle(.secondary).help("Zoom in time. Pinching works too.")
            Text(count).foregroundStyle(.secondary).monospacedDigit()
        }
        .frame(minHeight: 22)
        .font(.callout).padding(.horizontal, 12).padding(.vertical, 7)
    }

    private var count: String
    {
        session.count(movies.fileCount) + (movies.fileCount < movies.movies.count ? ", \(movies.movies.count) lenses" : "")
    }

    /// Around the rows of each movie
    private func frames(_ layout: TrackLayout) -> some View
    {
        ZStack(alignment: .topLeading) {
            ForEach(layout.groups, id: \.self) { group in
                RoundedRectangle(cornerRadius: 9).fill(.primary.opacity(0.06))
                    .overlay { RoundedRectangle(cornerRadius: 9).strokeBorder(.primary.opacity(0.18)) }
                    .frame(height: group.height).padding(.horizontal, 6).offset(y: group.top)
            }
        }
    }

    private func names(_ layout: TrackLayout) -> some View
    {
        let firsts = Set(layout.groups.map(\.rows.lowerBound))
        let widest = frames.map { TrackName.width(layout.height, shape($0)) }.max() ?? 0
        return ZStack(alignment: .topLeading) {
            ForEach(frames.indices, id: \.self) { row in
                TrackName(
                    session: session, row: frames[row], height: layout.height, shape: shape(frames[row]), pictureWidth: widest,
                    showsFile: firsts.contains(row)
                )
                .padding(.leading, 13).padding(.trailing, 8).offset(y: layout.tops[row])
            }
            Text(movies.timecode == nil ? "Seconds" : "Timecode").font(.caption2).foregroundStyle(.tertiary).padding(.trailing, 8)
                .frame(maxWidth: .infinity, alignment: .trailing).frame(height: TrackLayout.ruler).background(Color.mediaBackground)
                .modifier(StaysOnTop())
        }
        .frame(height: layout.bottom, alignment: .topLeading)
    }

    /// How wide a row's pictures are for their height. Extreme ones are cropped a little.
    private func shape(_ row: MovieFrames) -> Double
    {
        let photo = session.photos.indices.contains(row.movie) ? session.photos[row.movie] : nil
        return min(max(row.shape ?? photo.map { Double($0.width) / Double($0.height) } ?? 16 / 9, 0.5), 2.4)
    }

    private func tracks(_ width: Double, _ layout: TrackLayout, _ scale: Double) -> some View
    {
        let first = bounds.lowerBound
        let whole = (bounds.upperBound - first) * scale + 8
        let top = TrackLayout.start
        let rows = layout.bottom - top
        func x(_ moment: Double) -> Double
        {
            (moment - first) * scale + 4
        }
        return ScrollView(.horizontal) {
            ZStack(alignment: .topLeading) {
                ForEach(frames.indices, id: \.self) { row in
                    let i = frames[row].movie
                    Filmstrip(
                        frames: frames[row], length: movies.lengths[i], start: movies.starts[i], scale: scale,
                        height: layout.height, shape: shape(frames[row]),
                        visible: offset - x(-movies.starts[i])...offset + width - x(-movies.starts[i])
                    )
                    .offset(x: x(-movies.starts[i]), y: layout.tops[row])
                }
                // What not all movies show can't be used.
                shade(4, x(0)).frame(height: rows).offset(y: top)
                shade(x(movies.length), whole).frame(height: rows).offset(y: top)
                // Before the part that is chosen, so that its handles are on top
                Color.clear.contentShape(Rectangle()).frame(width: whole, height: layout.bottom).gesture(seeking(first, scale))
                chosen(x, rows, scale)
                ZStack(alignment: .topLeading) {
                    Color.mediaBackground.allowsHitTesting(false)
                    Ruler(first: first, scale: scale, visible: offset...offset + width, timecode: movies.timecode)
                    chosenTab(x, scale)
                }
                .frame(width: whole, height: TrackLayout.ruler, alignment: .topLeading)
                .modifier(StaysOnTop())
                Playhead(session: session, height: layout.bottom, x: x)
                SkimLine(skimmer: skimmer, height: layout.bottom, x: x)
            }
            .frame(width: whole, height: layout.bottom, alignment: .topLeading)
            .coordinateSpace(.named(Self.space))
            .onContinuousHover(coordinateSpace: .named(Self.space)) { hover in
                switch hover
                {
                case .active(let at):
                    let moment = min(max((at.x - 4) / scale + first, bounds.lowerBound), bounds.upperBound)
                    skimmer.place = (layout.row(at: at.y), moment, at.x - offset + Self.names)
                    for one in frames
                    {
                        one.show(moment)
                    }
                case .ended:
                    skimmer.place = nil
                    rest()
                }
            }
        }
        .scrollPosition($position)
        .onScrollGeometryChange(for: Double.self) {
            $0.contentOffset.x
        } action: { _, new in
            offset = new
        }
        .simultaneousGesture(
            MagnifyGesture().onChanged { pinch in
                let from = zoomBefore ?? zoom
                let all = self.scale(width, 0)
                let range = Foundation.log(max(Self.closest / all, 1.01))
                zoomBefore = from
                zoom = min(max(from + Foundation.log(Double(pinch.magnification)) / range, 0), 1)
            }.onEnded { _ in zoomBefore = nil })
    }

    private func shade(_ from: Double, _ to: Double) -> some View
    {
        Rectangle().fill(Color.mediaBackground.opacity(0.72)).frame(width: max(to - from, 0)).offset(x: from)
            .allowsHitTesting(false)
    }

    // MARK: The part to use

    /// Around the rows, with handles at both ends
    private func chosen(_ x: (Double) -> Double, _ rows: Double, _ scale: Double) -> some View
    {
        let width = max(session.playLength * scale, 2)
        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 4).strokeBorder(choiceColor, lineWidth: 2).allowsHitTesting(false)
            handle(rows).offset(x: -7).gesture(
                dragging(scale) { held, by in choose(start: held.start + by, end: held.start + held.length) })
            handle(rows).offset(x: width - 5).gesture(
                dragging(scale) { held, by in choose(start: held.start, end: held.start + held.length + by, keepsStart: true) })
        }
        .frame(width: width, height: rows, alignment: .topLeading)
        .offset(x: x(session.clipStart), y: TrackLayout.start - 4)
        .allowsHitTesting(isChoosing)
    }

    /// In the ruler, to move the whole part
    private func chosenTab(_ x: (Double) -> Double, _ scale: Double) -> some View
    {
        let width = max(session.playLength * scale, 2)
        return RoundedRectangle(cornerRadius: 4).fill(choiceColor)
            .overlay {
                if width > 40
                {
                    Text(String(format: "%.1f s", session.playLength)).font(.caption2.weight(.semibold)).monospacedDigit()
                        .foregroundStyle(.black)
                }
            }
            .frame(width: width, height: TrackLayout.ruler - 6)
            .contentShape(Rectangle())
            .gesture(dragging(scale) { held, by in choose(start: held.start + by, end: held.start + by + held.length, moves: true) })
            .help("Drag to move the part to use")
            .offset(x: x(session.clipStart), y: 4)
            .allowsHitTesting(isChoosing)
    }

    private var choiceColor: Color { isChoosing ? Self.accent : Color(white: 0.6) }

    private func handle(_ rows: Double) -> some View
    {
        Capsule().fill(choiceColor).frame(width: 5, height: 28).frame(width: 12, height: rows).contentShape(Rectangle())
            .onHover { $0 ? NSCursor.resizeLeftRight.push() : NSCursor.pop() }
    }

    private func dragging(_ scale: Double, _ change: @escaping ((start: Double, length: Double), Double) -> Void) -> some Gesture
    {
        // Measured in the window, as what is dragged moves along, and the ruler does so while the rows scroll.
        DragGesture(minimumDistance: 1, coordinateSpace: .global).updating($held) { _, held, _ in
            held = held ?? (session.clipStart, session.playLength)
        }.onChanged { drag in
            change(held ?? (session.clipStart, session.playLength), drag.translation.width / scale)
        }
    }

    /// Sets the part to use, within what all movies show and what is a possible length.
    private func choose(start: Double, end: Double, keepsStart: Bool = false, moves: Bool = false)
    {
        guard isChoosing else
        {
            return
        }
        let shortest = min(Session.clipLengths.lowerBound, movies.length)
        let longest = min(Session.clipLengths.upperBound, movies.length)
        var length = min(max(end - start, shortest), longest)
        var from = start
        if moves
        {
            from = min(max(start, 0), movies.length - length)
        }
        else if keepsStart
        {
            length = max(min(length, movies.length - start), shortest)
        }
        else
        {
            // The end stays, unless there is no room before it.
            from = min(max(start, 0), movies.length - shortest)
            length = end > from ? min(max(end - from, shortest), longest) : min(2, movies.length - from)
        }
        session.clipLength = length
        session.clipStart = max(from, 0)
    }

    /// In a splat that is done, a click goes to that moment.
    private func seeking(_ first: Double, _ scale: Double) -> some Gesture
    {
        DragGesture(minimumDistance: 0, coordinateSpace: .named(Self.space)).onChanged { drag in
            guard session.hasClip else
            {
                return
            }
            session.viewport.seek(min(max((drag.location.x - 4) / scale + first - session.clipStart, 0), session.playLength))
        }
    }
}
