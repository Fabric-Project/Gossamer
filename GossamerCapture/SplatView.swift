import GossamerCore
import SwiftUI

/// Chooses what a splat is made of and with, then shows it while it is made, and after. Drag to turn, drag with two fingers to
/// move, pinch to zoom.
@available(iOS 18, *) struct SplatView: View
{
    @ObservedObject var model: CaptureModel
    let take: CaptureModel.Saved
    @State private var maker = SplatMaker()
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase

    /// Whether there is nothing to see in 3D yet
    private var isChoosing: Bool
    {
        switch maker.step
        {
        case .picking, .choosing: true
        default: false
        }
    }

    var body: some View
    {
        NavigationStack {
            VStack(spacing: 0) {
                preview.frame(minHeight: 160)
                FrameStrip(maker: maker)
                if isChoosing
                {
                    SplatSettingsView(
                        options: $model.splatOptions, photoCount: maker.photos.count, hasDepth: maker.photos.contains(where: \.hasDepth)
                    )
                    .padding(.bottom, 12)
                }
                bottom.padding(.horizontal).padding(.bottom, 8)
            }
            .navigationTitle(isChoosing ? "New Splat" : "Splat").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                ToolbarItemGroup(placement: .primaryAction) {
                    if !isChoosing
                    {
                        Toggle("Cameras", systemImage: "camera", isOn: $maker.showsCameras)
                    }
                    if let url = maker.exported
                    {
                        ShareLink(item: url)
                    }
                }
            }
        }
        .task {
            maker.pick(take.url, frames: model.splatOptions.frames)
        }
        #if DEBUG // To test on a phone from a Mac: "1", or "full" for the largest settings
            .task {
                if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] == "full"
                {
                    model.splatOptions.preset = .full
                    model.splatOptions.frames = 120
                }
            }
            .onChange(of: maker.step) {
                if ProcessInfo.processInfo.environment["GOSSAMER_SPLAT"] != nil, maker.step == .choosing
                {
                    maker.make(take.url, model.splatOptions)
                }
            }
        #endif
        .onChange(of: model.splatOptions.frames) { maker.pick(take.url, frames: model.splatOptions.frames) }
        .onChange(of: maker.exported) { model.refresh() }
        .onChange(of: phase) { maker.pause(phase != .active) }
        .onChange(of: maker.isBusy, initial: true) { model.isMakingSplat = maker.isBusy }
        .onDisappear {
            maker.stop()
            model.isMakingSplat = false
        }
    }

    // MARK: Above

    private var preview: some View
    {
        SplatCanvas(viewport: maker.viewport) { maker.select($0) }
            .overlay {
                if maker.step == .choosing, !maker.isRecorded
                {
                    Text("The cameras and the splat appear here.").font(.callout).foregroundStyle(.secondary).allowsHitTesting(false)
                }
            }
            .overlay(alignment: .topLeading) {
                if let index = maker.selection
                {
                    FrameCard(maker: maker, index: index).id(index).padding(10)
                }
            }
    }

    // MARK: Below

    @ViewBuilder private var bottom: some View
    {
        VStack(spacing: 8) {
            switch maker.step
            {
            case .picking(let share): ProgressView("Picking the sharpest frames…", value: share)
            case .choosing:
                wide("Make Splat") { maker.make(take.url, model.splatOptions) }.buttonStyle(.borderedProminent)
                Text("Takes a few minutes. Pauses while you use another app.").font(.caption).foregroundStyle(.secondary)
            case .working(let title, let share, let remaining):
                ProgressView(value: share) {
                    Text(title)
                } currentValueLabel: {
                    if remaining > 0
                    {
                        Text("About \(Duration.seconds(remaining.rounded()), format: .units(width: .wide, maximumUnitCount: 1)) left")
                    }
                }
                if maker.splatCount > 0
                {
                    Text("\(maker.splatCount.formatted()) splats").font(.caption).monospacedDigit().foregroundStyle(.secondary)
                }
                LossGraph(losses: maker.losses)
                wide("Cancel") { maker.changeSettings() }.buttonStyle(.bordered)
            case .done(let splats, let match, let heldMatch):
                Text("\(splats.formatted()) splats").font(.callout)
                Text(
                    String(format: "Photo match %.1f dB", match) + (heldMatch.map { String(format: ", held-out match %.1f dB", $0) } ?? "")
                ).font(.caption).monospacedDigit().foregroundStyle(.secondary)
                LossGraph(losses: maker.losses)
                wide("Change Settings and Redo") { maker.changeSettings() }.buttonStyle(.bordered).disabled(maker.exported == nil)
            case .failed(let reason):
                Text(reason).font(.callout).multilineTextAlignment(.center)
                if !maker.photos.isEmpty
                {
                    wide("Change Settings and Redo") { maker.changeSettings() }.buttonStyle(.borderedProminent)
                }
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View
    {
        Button(action: action) { Text(title).frame(maxWidth: .infinity) }.controlSize(.large)
    }
}
