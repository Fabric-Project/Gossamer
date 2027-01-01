import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

/// What the cameras see, and the button.
struct CaptureView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.scenePhase) private var phase
    @State private var showsSession = false
    @State private var showsCameraSettings = false
    /// Whether another view is up, or still on its way down
    @State private var isCovered = false

    var body: some View
    {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(layers: model.camera.layers(isMain: true)).ignoresSafeArea().accessibilityLabel("Wide camera")
                .onTapGesture { model.aim(at: $0) }
            if model.showsDepth
            {
                DepthOverlay(live: model.live)
            }
            if let tapped = model.tapped, !model.isBusy
            {
                FocusMark(place: tapped, isAiming: model.isAiming)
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
                if let mac = model.detectedMac
                {
                    Button("Pair with \(mac)", action: model.pairDetectedMac)
                        .buttonStyle(.borderedProminent)
                }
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
        .onChange(of: phase) { new in
            if new == .active
            {
                model.browseReceiversAgain()
            }
        }
        .sheet(isPresented: $showsSession, onDismiss: { isCovered = false }) {
            SessionView(model: model).presentationDetents([.medium, .large])
        }
        .sheet(isPresented: $showsCameraSettings, onDismiss: { isCovered = false }) {
            CameraSettingsView(model: model).presentationDetents([.medium, .large])
        }
        .modifier(JoinAlert(model: model, isClear: !isCovered && !model.showsCameraRoll))
        .fullScreenCover(isPresented: $model.showsCameraRoll, onDismiss: { isCovered = false }) { CameraRollView(model: model) }
    }

    // MARK: Above

    private var top: some View
    {
        HStack(alignment: .top) {
            if model.cameras != nil || model.summary != nil
            {
                status
            }
            Spacer()
            otherCameras
        }
    }

    private var status: some View
    {
        Button(action: openSession) {
            StatusPanel(
                lens: model.cameras?.lenses.first, frameRate: model.cameras?.frameRate, notes: notes, session: model.summary,
                mac: model.macStatus, phones: model.phones, aim: model.aim)
        }
        .buttonStyle(.plain).accessibilityHint("Opens the session")
    }

    private var notes: [String]
    {
        guard let cameras = model.cameras else
        {
            return []
        }
        return [cameras.depth == nil ? "No LiDAR" : nil, cameras.hasSound ? nil : "No sound"].compactMap { $0 }
    }

    private var otherCameras: some View
    {
        VStack(alignment: .trailing, spacing: 8) {
            if let cameras = model.cameras, let lens = cameras.lenses.dropFirst().first
            {
                PictureInPicture(title: lens.name.title, width: lens.width, height: lens.height, frameRate: cameras.frameRate) {
                    CameraPreview(layers: model.camera.layers(isMain: false))
                }
            }
            if let cameras = model.cameras, let depth = cameras.depth
            {
                lidar(depth, cameras.depthRate)
            }
            if model.isBusy
            {
                LiveWay(live: model.live)
            }
        }
    }

    private func lidar(_ size: CMVideoDimensions, _ frameRate: Int) -> some View
    {
        Button {
            model.showsDepth.toggle()
        } label: {
            PictureInPicture(
                title: "LiDAR", width: Int(size.width), height: Int(size.height), frameRate: frameRate, isHighlighted: model.showsDepth
            ) {
                DepthView(live: model.live)
            }
        }
        .buttonStyle(.plain)
        .accessibilityHint("Shows it over the main picture too").accessibilityAddTraits(model.showsDepth ? .isSelected : [])
    }

    // MARK: Below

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
            else if model.isAwaitingFocus
            {
                Text("Focusing…").font(.title3)
            }
            else if model.canAim, let aim = model.aim
            {
                ExposureBar(model: model, bias: aim.bias)
            }
            HStack(spacing: 0) {
                cameraRollButton.frame(maxWidth: .infinity, alignment: .leading)
                RecordButton(model: model)
                HStack(spacing: 0) {
                    symbolButton("Camera", "slider.horizontal.3", action: openCameraSettings)
                    symbolButton("Session", "iphone.gen3.radiowaves.left.and.right", action: openSession)
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
            }
        }
        .padding(12)
        .background(.black.opacity(0.4), in: .rect(cornerRadius: 24))
    }

    private var cameraRollButton: some View
    {
        Button {
            isCovered = true
            model.showsCameraRoll = true
        } label: {
            if let latest = model.latest
            {
                FilePicture(file: latest, side: 52)
            }
            else
            {
                Image(systemName: "photo.on.rectangle").font(.title2).frame(width: 52, height: 52)
            }
        }
        .accessibilityLabel("Camera Roll").disabled(model.isBusy)
    }

    private func symbolButton(_ title: String, _ symbol: String, action: @escaping () -> Void) -> some View
    {
        Button(action: action) { Image(systemName: symbol).font(.title2).frame(width: 48, height: 56) }.accessibilityLabel(title)
    }

    private func openSession()
    {
        isCovered = true
        showsSession = true
    }

    private func openCameraSettings()
    {
        isCovered = true
        showsCameraSettings = true
    }
}
