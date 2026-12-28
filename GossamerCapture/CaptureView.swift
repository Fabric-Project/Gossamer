import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

/// What the cameras see, and the button.
struct CaptureView: View
{
    @Bindable var model: CaptureModel
    @State private var showsTakes = false
    @State private var showsPhones = false

    var body: some View
    {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(layer: model.camera.previews[0]).ignoresSafeArea().accessibilityLabel("Wide camera")
            if model.showsDepth, let depth = model.depth
            {
                // As large as the camera's picture behind it, which has the same shape
                GeometryReader { place in
                    Image(decorative: depth, scale: 1).resizable().interpolation(.low).scaledToFill().frame(
                        width: place.size.width, height: place.size.height
                    ).clipped()
                }
                .opacity(0.65).ignoresSafeArea().allowsHitTesting(false).accessibilityHidden(true)
            }
            if case .unavailable(let reason) = model.activity
            {
                ContentUnavailableView("No Camera", systemImage: "video.slash", description: Text(reason))
            }
            VStack(spacing: 12) {
                top
                Spacer()
                if let text = model.problem ?? model.note
                {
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
                if model.isBusy, let pose = model.pose
                {
                    WayView(way: model.way, now: pose)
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
            else if model.part == .following
            {
                Text(model.joined.map { "\($0.name) starts the recording" } ?? "Choose a phone to follow").font(.callout)
            }
            Picker("Mode", selection: $model.mode) { ForEach(CaptureModel.Mode.allCases) { Text($0.rawValue).tag($0) } }
                .pickerStyle(.segmented).frame(width: 160).disabled(model.isBusy)
            HStack {
                Button {
                    showsTakes = true
                } label: {
                    Image(systemName: "film.stack").font(.title2).frame(width: 56, height: 56)
                }
                .accessibilityLabel("Takes").disabled(model.isBusy)
                Spacer()
                RecordButton(model: model)
                Spacer()
                Button {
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
