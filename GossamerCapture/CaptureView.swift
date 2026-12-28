import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

/// What the cameras see, and the button.
struct CaptureView: View
{
    @ObservedObject var model: CaptureModel
    @State private var showsTakes = false
    @State private var showsPhones = false
    /// Whether a sheet is up, or still on its way down
    @State private var isCovered = false

    var body: some View
    {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(layer: model.camera.previews[0]).ignoresSafeArea().accessibilityLabel("Wide camera")
            if model.showsDepth
            {
                DepthOverlay(live: model.live)
            }
            if case .unavailable(let reason) = model.activity
            {
                EmptyNote(title: "No Camera", symbol: "video.slash", reason: reason)
            }
            VStack(spacing: 12) {
                if let notice = model.notice
                {
                    Label(notice, systemImage: "iphone.gen3.radiowaves.left.and.right").font(.callout).padding(10)
                        .background(.black.opacity(0.6), in: .capsule).transition(.opacity)
                }
                top
                Spacer()
                if let text = model.problem ?? model.note
                {
                    Text(text).font(.callout).padding(10).background(.black.opacity(0.6), in: .rect(cornerRadius: 10))
                }
                bottom
            }
            .padding()
            .animation(.default, value: model.notice)
        }
        .task { await model.start() }
        .sheet(isPresented: $showsTakes, onDismiss: { isCovered = false }) { TakesView(model: model) }
        .sheet(isPresented: $showsPhones, onDismiss: { isCovered = false }) {
            PhonesView(model: model).presentationDetents([.medium, .large])
        }
        .modifier(JoinAlert(model: model, isClear: !isCovered && model.fresh == nil))
        .fullScreenCover(item: $model.fresh) { take in
            if #available(iOS 18, *)
            {
                SplatView(model: model, take: take)
            }
        }
    }

    private var top: some View
    {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 4) {
                if let cameras = model.cameras
                {
                    ForEach(cameras.lenses, id: \.name) { lens in Text("\(lens.name.title) \(lens.width) × \(lens.height)") }
                    Text(cameras.depth.map { "LiDAR \($0.width) × \($0.height)" } ?? "No LiDAR")
                    if !cameras.hasSound
                    {
                        Text("No sound")
                    }
                }
            }
            .font(.caption.monospacedDigit())
            .padding(8)
            .background(.black.opacity(0.5), in: .rect(cornerRadius: 8))
            Spacer()
            VStack(alignment: .trailing, spacing: 8) {
                if (model.cameras?.lenses.count ?? 0) > 1
                {
                    CameraPreview(layer: model.camera.previews[1]).frame(width: 96, height: 128).clipShape(.rect(cornerRadius: 10))
                        .accessibilityLabel("Second camera")
                }
                if model.isBusy
                {
                    LiveWay(live: model.live)
                }
                if model.cameras?.depth != nil
                {
                    Toggle("LiDAR", systemImage: "circle.grid.3x3.fill", isOn: $model.showsDepth).toggleStyle(.button).font(.caption).tint(
                        .orange
                    ).background(.black.opacity(0.4), in: .capsule)
                }
            }
        }
    }

    @ViewBuilder private var sessionState: some View
    {
        VStack(spacing: 2) {
            if let next = model.nextTake
            {
                Text("\(next.session) · Take \(next.number)").font(.callout.bold())
                Text(model.phones.isEmpty ? "Waiting for others to join" : "With \(model.phones.map(\.status.name).formatted())")
                    .font(.caption)
            }
            else if let leader = model.joined
            {
                Text(leader.session.name).font(.callout.bold())
                Text(model.phones.isEmpty ? "Looking for \(leader.name)…" : "\(leader.name) starts the recording").font(.caption)
            }
        }
        .multilineTextAlignment(.center)
    }

    private var bottom: some View
    {
        VStack(spacing: 16) {
            if case .recording(let since) = model.activity
            {
                Text(since, style: .timer).font(.title2.monospacedDigit()).foregroundStyle(.red)
            }
            else if model.activity == .armed
            {
                Text("Starting…").font(.title3)
            }
            else if model.part != .alone
            {
                sessionState
            }
            if CaptureModel.makesSplats
            {
                Picker("Mode", selection: $model.mode) { ForEach(CaptureModel.Mode.allCases) { Text($0.rawValue).tag($0) } }
                    .pickerStyle(.segmented).frame(width: 160).disabled(model.isBusy)
            }
            HStack {
                Button {
                    isCovered = true
                    showsTakes = true
                } label: {
                    Image(systemName: "film.stack").font(.title2).frame(width: 56, height: 56)
                }
                .accessibilityLabel("Takes").disabled(model.isBusy)
                Spacer()
                RecordButton(model: model)
                Spacer()
                Button {
                    isCovered = true
                    showsPhones = true
                } label: {
                    Image(systemName: model.mode == .moving ? "iphone.gen3.radiowaves.left.and.right" : "slider.horizontal.3").font(.title2)
                        .frame(width: 56, height: 56)
                }
                .accessibilityLabel(model.mode == .moving ? "Phones and settings" : "Settings")
            }
        }
        .padding(12)
        .background(.black.opacity(0.4), in: .rect(cornerRadius: 24))
    }
}
