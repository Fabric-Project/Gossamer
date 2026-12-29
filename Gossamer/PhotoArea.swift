import GossamerCore
import SwiftUI
import simd

/// All photos in the order they were taken, marked by what became of them.
struct PhotoArea: View
{
    @Bindable var session: Session
    @State private var columns = 1
    @FocusState private var isFocused: Bool
    private static let smallest = 96.0, spacing = 10.0, margin = 12.0

    var body: some View
    {
        let aspect = Self.usualAspect(session.photos)
        let problems = session.problems
        let shown = session.showsProblems ? problems : Array(session.photos.indices)
        let tiles = PhotoTile.all(shown, of: session.photos)
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                if session.found != nil
                {
                    Picker("Show", selection: $session.showsProblems) {
                        Text("All \(session.photos.count.formatted())").tag(false)
                        Text("Needs Attention \(problems.count.formatted())").tag(true)
                    }
                    .pickerStyle(.segmented).labelsHidden().fixedSize().disabled(problems.isEmpty && !session.showsProblems)
                }
                if let first = session.captures.first
                {
                    CaptureLabel(file: first).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer()
                if session.found != nil
                {
                    ViewThatFits(in: .horizontal) {
                        tallies(isShort: false)
                        tallies(isShort: true)
                    }
                }
                else
                {
                    Text(session.count(session.photos.count)).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .frame(minHeight: 22)
            .font(.callout).padding(.horizontal, 12).padding(.vertical, 7)
            Divider()
            ScrollViewReader { reader in
                ScrollView {
                    LazyVGrid(
                        columns: [GridItem(.adaptive(minimum: Self.smallest, maximum: 140), spacing: Self.spacing)], spacing: Self.spacing
                    ) {
                        ForEach(tiles, id: \.self) { tile in
                            if session.photos.indices.contains(tile.photo)
                            { // SwiftUI may still draw photos that are gone.
                                let photo = session.photos[tile.photo]
                                Button {
                                    session.select(tile.photo)
                                } label: {
                                    Color.clear.aspectRatio(aspect, contentMode: .fit)
                                        .overlay {
                                            Thumbnail(
                                                photo: photo, status: session.status(tile.photo),
                                                isSelected: session.selection == tile.photo, isDepth: tile.isDepth
                                            ).id(photo.id)
                                        }.contentShape(Rectangle())
                                }
                                .buttonStyle(.plain).id(tile)
                            }
                        }
                    }
                    .padding(Self.margin)
                    .onGeometryChange(for: Double.self) {
                        $0.size.width
                    } action: {
                        columns = max(Int(($0 - 2 * Self.margin + Self.spacing) / (Self.smallest + Self.spacing)), 1)
                    }
                }
                .background(Color.mediaBackground)
                .focusable().focusEffectDisabled().focused($isFocused)
                .onKeyPress(keys: [.leftArrow, .rightArrow, .upArrow, .downArrow], phases: [.down, .repeat]) { press in
                    if [.leftArrow, .rightArrow].contains(press.key)
                    {
                        session.move(press.key == .leftArrow ? -1 : 1)
                        return .handled
                    }
                    // To the photo in the row above or below
                    let at = tiles.firstIndex { $0.photo == session.selection } ?? 0
                    let next = at + (press.key == .upArrow ? -columns : columns)
                    if tiles.indices.contains(next)
                    {
                        session.select(tiles[next].photo)
                    }
                    return .handled
                }
                .onAppear { isFocused = true }
                .onChange(of: session.selection) { _, i in
                    guard let i else
                    {
                        return
                    }
                    isFocused = true
                    withAnimation { reader.scrollTo(PhotoTile(photo: i)) }
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    /// Of most photos, so that those fill their place. Others fit inside it.
    private static func usualAspect(_ photos: [PhotoInfo]) -> Double
    {
        let counts = Dictionary(photos.map { (Double($0.width) / Double($0.height), 1) }, uniquingKeysWith: +)
        return min(max(counts.max { ($0.value, $0.key) < ($1.value, $1.key) }?.key ?? 4 / 3, 0.6), 2)
    }

    /// `isShort` leaves out the words, for a narrow window.
    private func tallies(isShort: Bool) -> some View
    {
        HStack(spacing: 12) {
            tally(.used, session.statuses.count { $0 == .used }, "used", isShort)
            tally(.heldOut, session.heldCount, "held out", isShort)
            tally(
                .doubtful(.fewPoints), session.statuses.count { if case .doubtful = $0 { true } else { false } }, "used with doubts", isShort)
            tally(.leftOut(.unclear), session.leftOutCount, "left out", isShort)
        }
    }

    @ViewBuilder private func tally(_ status: PhotoStatus, _ count: Int, _ what: String, _ isShort: Bool) -> some View
    {
        if count > 0, let symbol = status.symbol
        {
            HStack(spacing: 4) {
                Image(systemName: symbol).foregroundStyle(status.color)
                Text(isShort ? count.formatted() : "\(count.formatted()) \(what)").foregroundStyle(.secondary).lineLimit(1)
            }
            .help("\(count.formatted()) \(what)")
            .accessibilityElement(children: .ignore).accessibilityLabel("\(count.formatted()) \(what)")
        }
    }
}
