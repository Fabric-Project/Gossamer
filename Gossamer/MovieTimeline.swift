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
    /// The part to use as it was when a drag began
    @State private var held: (start: Double, length: Double)?

    private static let names = 150.0, ruler = 22.0, gap = 4.0, closest = 900.0, space = "movies"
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
                let count = Double(frames.count)
                let width = max(area.size.width - Self.names, 50)
                let height = min(max((area.size.height - Self.ruler - 8) / count - Self.gap, 44), 130)
                let scale = scale(width)
                ScrollView(.vertical) {
                    HStack(alignment: .top, spacing: 0) {
                        VStack(spacing: Self.gap) {
                            Color.clear.frame(height: Self.ruler - Self.gap)
                            ForEach(frames.indices, id: \.self) { name(frames[$0], height) }
                        }
                        .frame(width: Self.names)
                        tracks(width, height, scale).frame(width: width)
                    }
                    .padding(.bottom, 8)
                }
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

    private func name(_ row: MovieFrames, _ height: Double) -> some View
    {
        let i = row.movie
        let status = row.isDepth ? .waiting : session.status(i)
        let isSelected = session.selection == i && !row.isDepth
        return Button {
            session.select(i)
        } label: {
            CurrentFrame(frames: row)
                .frame(width: Self.names - 12, height: height)
                .clipShape(RoundedRectangle(cornerRadius: 5))
                .overlay(alignment: .bottomLeading) {
                    let photo = session.photos.indices.contains(i) ? session.photos[i] : nil
                    (Text(photo?.capture == nil ? "" : "\(Image(systemName: CaptureLabel.symbol)) ") + Text(photo.map(session.name) ?? ""))
                        .font(.caption2).lineLimit(1).truncationMode(.head)
                        .padding(.horizontal, 5).padding(.vertical, 1).background(.regularMaterial, in: Capsule()).padding(3)
                }
                .overlay(alignment: .topLeading) {
                    if let title = row.isDepth ? "LiDAR" : session.photos.indices.contains(i) ? session.photos[i].lensName?.title : nil
                    {
                        Text(title).font(.caption2.weight(.semibold)).padding(.horizontal, 5).padding(.vertical, 1)
                            .background(.regularMaterial, in: Capsule()).padding(3)
                    }
                }
                .overlay(alignment: .topTrailing) {
                    if let symbol = status.symbol
                    {
                        Image(systemName: symbol).symbolRenderingMode(.palette).foregroundStyle(.white, status.color).font(
                            .system(size: 13)
                        ).padding(4).shadow(radius: 1)
                    }
                }
                .overlay {
                    RoundedRectangle(cornerRadius: 5).strokeBorder(
                        isSelected ? .blue : status.symbol != nil ? status.color : .clear, lineWidth: isSelected ? 3 : 1)
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Movie \(i + 1)" + (row.isDepth ? ", LiDAR depth" : "")).accessibilityValue(status.title)
        .help(row.isDepth ? "How far LiDAR says things are: red is near, blue is 5 meters away, black is unknown" : status.title.isEmpty ? movies.movies[i].path : "\(movies.movies[i].path)\n\(status.title)")
    }

    private func tracks(_ width: Double, _ height: Double, _ scale: Double) -> some View
    {
        let first = bounds.lowerBound
        let whole = (bounds.upperBound - first) * scale + 8
        let rows = Double(frames.count) * (height + Self.gap)
        func x(_ moment: Double) -> Double
        {
            (moment - first) * scale + 4
        }
        return ScrollView(.horizontal) {
            ZStack(alignment: .topLeading) {
                Ruler(first: first, scale: scale, visible: offset...offset + width).frame(width: whole, height: Self.ruler)
                ForEach(frames.indices, id: \.self) { row in
                    let i = frames[row].movie
                    Filmstrip(
                        frames: frames[row], length: movies.lengths[i], start: movies.starts[i], scale: scale, height: height,
                        visible: offset - x(-movies.starts[i])...offset + width - x(-movies.starts[i])
                    )
                    .offset(x: x(-movies.starts[i]), y: Self.ruler + Double(row) * (height + Self.gap))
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
                switch hover
                {
                case .active(let at):
                    let moment = min(max((at.x - 4) / scale + first, bounds.lowerBound), bounds.upperBound)
                    let row = min(max(Int((at.y - Self.ruler) / (height + Self.gap)), 0), frames.count - 1)
                    skimmer.place = (row, moment, at.x - offset + Self.names)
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
        Rectangle().fill(Color(nsColor: .windowBackgroundColor).opacity(0.72)).frame(width: max(to - from, 0)).offset(x: from)
            .allowsHitTesting(false)
    }

    // MARK: The part to use

    private func chosen(_ x: (Double) -> Double, _ rows: Double, _ scale: Double) -> some View
    {
        let from = x(session.clipStart)
        let width = max(session.playLength * scale, 2)
        let color = isChoosing ? Self.accent : .secondary
        return ZStack(alignment: .topLeading) {
            UnevenRoundedRectangle(topLeadingRadius: 4, topTrailingRadius: 4).fill(color.opacity(0.85)).frame(
                width: width, height: Self.ruler - 6
            ).offset(y: 4)
                .overlay {
                    if width > 60
                    {
                        Text(String(format: "%.1f s", session.playLength)).font(.caption2.weight(.semibold)).monospacedDigit()
                            .foregroundStyle(.black).offset(y: 4)
                    }
                }
                .contentShape(Rectangle())
                .gesture(dragging(scale) { held, by in choose(start: held.start + by, end: held.start + by + held.length, moves: true) })
                .help("Drag to move the part to use")
            RoundedRectangle(cornerRadius: 4).strokeBorder(color, lineWidth: 2).frame(width: width, height: rows).offset(y: Self.ruler - 2)
                .allowsHitTesting(false)
            handle(color, rows).offset(x: -7).gesture(
                dragging(scale) { held, by in choose(start: held.start + by, end: held.start + held.length) })
            handle(color, rows).offset(x: width - 5).gesture(
                dragging(scale) { held, by in choose(start: held.start, end: held.start + held.length + by, keepsStart: true) })
        }
        .offset(x: from)
        .allowsHitTesting(isChoosing)
    }

    private func handle(_ color: Color, _ rows: Double) -> some View
    {
        Capsule().fill(color).frame(width: 5, height: 28).frame(width: 12, height: rows).contentShape(Rectangle()).offset(y: Self.ruler - 2)
            .onHover { $0 ? NSCursor.resizeLeftRight.push() : NSCursor.pop() }
    }

    private func dragging(_ scale: Double, _ change: @escaping ((start: Double, length: Double), Double) -> Void) -> some Gesture
    {
        DragGesture(minimumDistance: 1, coordinateSpace: .named(Self.space)).onChanged { drag in
            let from = held ?? (session.clipStart, session.playLength)
            held = from
            change(from, drag.translation.width / scale)
        }.onEnded { _ in held = nil }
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
