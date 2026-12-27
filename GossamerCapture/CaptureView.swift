import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI

/// What the cameras see, and the button.
struct CaptureView: View {
    @Bindable var model: CaptureModel
    @State private var showsTakes = false
    @State private var showsPhones = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(layer: model.camera.previews[0]).ignoresSafeArea().accessibilityLabel("Wide camera")
            if case .unavailable(let reason) = model.activity {
                ContentUnavailableView("No Camera", systemImage: "video.slash", description: Text(reason))
            }
            VStack(spacing: 12) {
                top
                Spacer()
                if let text = model.problem ?? model.note {
                    Text(text).font(.callout).padding(10).background(.black.opacity(0.6), in: .rect(cornerRadius: 10))
                }
                bottom
            }
            .padding()
        }
        .task { await model.start() }
        .sheet(isPresented: $showsTakes) { TakesView(model: model) }
        .sheet(isPresented: $showsPhones) { PhonesView(model: model).presentationDetents([.medium, .large]) }
        .fullScreenCover(item: $model.fresh) { SplatView(model: model, take: $0) }
    }

    private var top: some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 4) {
                if let cameras = model.cameras {
                    ForEach(cameras.lenses, id: \.name) { lens in Text("\(lens.name.title) \(lens.width) × \(lens.height)") }
                    Text(cameras.depth.map { "LiDAR \($0.width) × \($0.height)" } ?? "No LiDAR")
                    if !cameras.hasSound { Text("No sound") }
                }
            }
            .font(.caption.monospacedDigit())
            .padding(8)
            .background(.black.opacity(0.5), in: .rect(cornerRadius: 8))
            Spacer()
            if (model.cameras?.lenses.count ?? 0) > 1 {
                CameraPreview(layer: model.camera.previews[1]).frame(width: 96, height: 128).clipShape(.rect(cornerRadius: 10)).accessibilityLabel("Second camera")
            }
        }
    }

    private var bottom: some View {
        VStack(spacing: 16) {
            if case .recording(let since) = model.activity { Text(since, style: .timer).font(.title2.monospacedDigit()).foregroundStyle(.red) }
            else if model.activity == .armed { Text("Starting…").font(.title3) }
            else if model.part == .following { Text(model.joined.map { "\($0.name) starts the recording" } ?? "Choose a phone to follow").font(.callout) }
            Picker("Mode", selection: $model.mode) { ForEach(CaptureModel.Mode.allCases) { Text($0.rawValue).tag($0) } }
                .pickerStyle(.segmented).frame(width: 160).disabled(model.isBusy)
            HStack {
                Button { showsTakes = true } label: { Image(systemName: "film.stack").font(.title2).frame(width: 56, height: 56) }
                    .accessibilityLabel("Takes").disabled(model.isBusy)
                Spacer()
                RecordButton(model: model)
                Spacer()
                Button { showsPhones = true } label: {
                    Image(systemName: model.mode == .moving ? "iphone.gen3.radiowaves.left.and.right" : "slider.horizontal.3").font(.title2).frame(width: 56, height: 56)
                }
                .accessibilityLabel(model.mode == .moving ? "Phones and settings" : "Settings")
            }
        }
        .padding(12)
        .background(.black.opacity(0.4), in: .rect(cornerRadius: 24))
    }
}

private struct RecordButton: View {
    let model: CaptureModel

    private var isRecording: Bool { if case .recording = model.activity { true } else { false } }

    var body: some View {
        Button(action: model.press) {
            ZStack {
                Circle().stroke(.white, lineWidth: 4).frame(width: 72, height: 72)
                RoundedRectangle(cornerRadius: isRecording ? 6 : 30).fill(.red).frame(width: isRecording ? 30 : 60, height: isRecording ? 30 : 60)
            }
        }
        .disabled(!isRecording && !model.canRecord)
        .opacity(isRecording || model.canRecord ? 1 : 0.4)
        .accessibilityLabel(isRecording ? "Stop" : "Record")
        .animation(.snappy, value: isRecording)
    }
}

extension CaptureInfo.LensName {
    var title: String { switch self { case .wide: "Wide"; case .telephoto: "Telephoto"; case .ultraWide: "Ultra wide" } }
}

/// Shows a camera straight from the system, without its frames passing through the app.
private struct CameraPreview: UIViewRepresentable {
    let layer: AVCaptureVideoPreviewLayer

    final class Host: UIView {
        var shown: CALayer? { didSet { oldValue?.removeFromSuperlayer(); if let shown { layer.addSublayer(shown) } } }
        override func layoutSubviews() {
            super.layoutSubviews()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            shown?.frame = bounds
            CATransaction.commit()
        }
    }

    func makeUIView(context: Context) -> Host { let host = Host(); host.shown = layer; return host }
    func updateUIView(_ host: Host, context: Context) {}
}
