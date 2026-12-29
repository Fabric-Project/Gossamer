import GossamerCore
import SwiftUI

/// A saved splat. Drag to turn, drag with two fingers to move, pinch to zoom.
@available(iOS 18, *) struct SavedSplatView: View
{
    let splat: CaptureModel.Saved
    @State private var viewer = SplatViewer()
    @Environment(\.dismiss) private var dismiss

    var body: some View
    {
        NavigationStack {
            SplatCanvas(viewport: viewer.viewport) { _ in }
                .ignoresSafeArea(edges: .bottom)
                .overlay { status }
                .navigationTitle(splat.title).navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                    ToolbarItem(placement: .primaryAction) { ShareLink(item: splat.url) }
                }
        }
        .task { viewer.open(splat.url) }
        .onDisappear { viewer.close() }
    }

    @ViewBuilder private var status: some View
    {
        switch viewer.state
        {
        case .opening: ProgressView("Opening…")
        case .failed(let reason): EmptyNote(title: "Can't Open Splat", symbol: "cube.transparent", reason: reason)
        case .shown(let splats):
            Text("\(splats.formatted()) splats").font(.caption).monospacedDigit()
                .padding(.horizontal, 10).padding(.vertical, 5).background(.black.opacity(0.5), in: .capsule)
                .frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 8).allowsHitTesting(false)
        }
    }
}
