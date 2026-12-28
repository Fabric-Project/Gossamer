import AVFoundation
import GossamerCapture
import GossamerCore
import simd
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
            if model.showsDepth, let depth = model.depth {
                // As large as the camera's picture behind it, which has the same shape
                GeometryReader { place in
                    Image(decorative: depth, scale: 1).resizable().interpolation(.low).scaledToFill().frame(width: place.size.width, height: place.size.height).clipped()
                }
                .opacity(0.65).ignoresSafeArea().allowsHitTesting(false).accessibilityHidden(true)
            }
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
            VStack(alignment: .trailing, spacing: 8) {
                if (model.cameras?.lenses.count ?? 0) > 1 {
                    CameraPreview(layer: model.camera.previews[1]).frame(width: 96, height: 128).clipShape(.rect(cornerRadius: 10)).accessibilityLabel("Second camera")
                }
                if model.isBusy, let pose = model.pose { WayView(way: model.way, now: pose) }
                if model.cameras?.depth != nil {
                    Toggle("LiDAR", systemImage: "circle.grid.3x3.fill", isOn: $model.showsDepth).toggleStyle(.button).font(.caption).tint(.orange).background(.black.opacity(0.4), in: .capsule)
                }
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

/// Where the phone went so far, seen from above, and where it looks. Red where it can't tell for sure.
private struct WayView: View {
    private let way: [PoseSample], now: PoseSample

    init(way: [PoseSample], now: PoseSample) {
        let even = PoseSample.even(way + [now]) // In meters, if LiDAR tells
        (self.way, self.now) = (even.dropLast(), even.last!)
    }

    /// Too few details to go by
    private static func isUnsure(_ pose: PoseSample) -> Bool { pose.support < 20 }

    var body: some View {
        VStack(spacing: 4) {
            Canvas { context, size in
                let places = way.map(\.place) + [now.place]
                let low = places.reduce(now.place) { simd_min($0, $1) }, high = places.reduce(now.place) { simd_max($0, $1) }, middle = (low + high) / 2
                let scale = (Float(size.width) - 24) / max(high.x - low.x, high.y - low.y, 0.3 * now.distance)
                func at(_ p: SIMD3<Float>) -> CGPoint { CGPoint(x: size.width / 2 + CGFloat((p.x - middle.x) * scale), y: size.height / 2 - CGFloat((p.y - middle.y) * scale)) }
                for (from, to) in zip(way, way.dropFirst() + [now]) {
                    context.stroke(Path { $0.move(to: at(from.place)); $0.addLine(to: at(to.place)) }, with: .color(Self.isUnsure(to) ? .red : .green), lineWidth: 2)
                }
                // What the camera sees, 12 points long
                let back = simd_float3x3(simd_quatf(vector: now.turn)).transpose
                let eye = at(now.place)
                // Pictures are stored on their side, so left and right are along y.
                func side(_ y: Float) -> CGPoint { let d = back * SIMD3(0, y, 1); return CGPoint(x: eye.x + CGFloat(d.x) * 14, y: eye.y - CGFloat(d.y) * 14) }
                context.fill(Path { $0.move(to: eye); $0.addLine(to: side(-0.5)); $0.addLine(to: side(0.5)); $0.closeSubpath() }, with: .color(.white.opacity(0.7)))
                context.fill(Path(ellipseIn: CGRect(x: eye.x - 3, y: eye.y - 3, width: 6, height: 6)), with: .color(Self.isUnsure(now) ? .red : .white))
            }
            .frame(width: 96, height: 96)
            Text(Self.isUnsure(now) ? "Lost, go slower" : length).font(.caption2.monospacedDigit()).foregroundStyle(Self.isUnsure(now) ? .red : .white)
        }
        .padding(4).background(.black.opacity(0.5), in: .rect(cornerRadius: 10))
        .accessibilityElement().accessibilityLabel("Way of the camera").accessibilityValue(Self.isUnsure(now) ? "Lost, go slower" : length)
    }

    private var length: String {
        let length = zip(way, way.dropFirst()).reduce(Float(0)) { $0 + simd_distance($1.0.place, $1.1.place) }
        return now.perMeter > 0 ? String(format: "%.1f m", length) : "Following"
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
