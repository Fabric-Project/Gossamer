import GossamerCore
import SwiftUI

/// All frames in the order they were filmed, marked by what became of them.
@available(iOS 18, *) struct FrameStrip: View
{
    let maker: SplatMaker
    @State private var showsProblems = false

    var body: some View
    {
        let problems = maker.problems
        let shown = showsProblems && !problems.isEmpty ? problems : Array(maker.photos.indices)
        VStack(spacing: 6) {
            HStack {
                if problems.isEmpty
                {
                    Text("\(maker.photos.count) frames").foregroundStyle(.secondary)
                }
                else
                {
                    Picker("Show", selection: $showsProblems) {
                        Text("All \(maker.photos.count)").tag(false)
                        Text("Needs Attention \(problems.count)").tag(true)
                    }
                    .pickerStyle(.segmented)
                }
                Spacer()
                let used = maker.statuses.count { $0 == .used }
                if used > 0
                {
                    Label("\(used) used", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                }
                let held = maker.statuses.count { $0 == .heldOut }
                if held > 0
                {
                    Label("\(held) held out", systemImage: "eye.slash.circle.fill").foregroundStyle(.blue)
                }
            }
            .font(.caption).monospacedDigit().padding(.horizontal)
            ScrollViewReader { reader in
                ScrollView(.horizontal) {
                    HStack(spacing: 4) { // Not lazy: each picture is read from the movie, which should happen once
                        ForEach(PhotoTile.all(shown, of: maker.photos), id: \.self) { tile in
                            if maker.photos.indices.contains(tile.photo)
                            { // SwiftUI may still draw frames that are gone.
                                Button {
                                    maker.select(maker.selection == tile.photo ? nil : tile.photo)
                                } label: {
                                    Thumbnail(
                                        photo: maker.photos[tile.photo], status: maker.status(tile.photo),
                                        isSelected: maker.selection == tile.photo, longestSide: 240, isDepth: tile.isDepth)
                                }
                                .buttonStyle(.plain).id(tile)
                            }
                        }
                    }
                    .padding(.horizontal)
                }
                .scrollIndicators(.hidden)
                .onChange(of: maker.selection) { _, i in
                    if let i { withAnimation { reader.scrollTo(PhotoTile(photo: i), anchor: .center) } }
                }
            }
            .frame(height: 76)
        }
        .padding(.vertical, 8)
    }
}
