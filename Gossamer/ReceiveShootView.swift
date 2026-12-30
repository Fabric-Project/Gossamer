import CoreImage.CIFilterBuiltins
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

struct ReceiveShootView: View
{
    @State private var showingCode = false
    @State private var choosing = false
    @State private var receiver: ShootReceiver?
    @State private var folder: URL?
    @State private var latestShoot: URL?
    @State private var status: [String: String] = [:]

    var body: some View
    {
        VStack(alignment: .leading) {
            Text("Receive Shoot").font(.title).bold()
            if let receiver
            {
                Text("On the lead iPhone, open Camera Roll and scan this Mac’s QR code. Keep the code private.")
                Button("Show QR Code") { showingCode = true }
                    .popover(isPresented: $showingCode) { PairingCode(code: receiver.code) }
                Button("Stop Receiving", role: .destructive, action: stop)
            }
            else
            {
                Text("Choose where to save the original movies. Only share the pairing code with a trusted rig.")
                Button("Choose Folder…") { choosing = true }
            }
            if let folder { Text(folder.path).foregroundStyle(.secondary).textSelection(.enabled) }
            if let latestShoot
            {
                Button("Open Received Shoot in Finder") { NSWorkspace.shared.open(latestShoot) }
            }
            List(status.keys.sorted(), id: \.self) { key in
                LabeledContent(key, value: status[key] ?? "")
            }
        }
        .padding()
        .frame(minWidth: 480, minHeight: 340)
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.folder]) { result in
            do
            {
                let directory = try result.get()
                folder = directory
                status = [:]
                latestShoot = nil
                receiver = try ShootReceiver(folder: directory, verified: { latestShoot = $0 }) { name, message in
                    status[name] = message
                }
            }
            catch { status["Receiver"] = error.localizedDescription }
        }
        .onDisappear(perform: stop)
    }

    private func stop()
    {
        receiver?.stop()
        receiver = nil
        status["Receiver"] = "Stopped"
    }
}

struct ReceiveShootButton: View
{
    @Environment(\.openWindow) private var openWindow
    var body: some View
    {
        Button("Receive Shoot…") { openWindow(id: "receive-shoot") }
    }
}

private struct PairingCode: View
{
    let code: String

    private static let context = CIContext()

    private var qrImage: CGImage?
    {
        let generator = CIFilter.qrCodeGenerator()
        generator.message = Data(ShootTransfer.qrPayload(code).utf8)
        guard let output = generator.outputImage else { return nil }
        return Self.context.createCGImage(output, from: output.extent)
    }

    var body: some View
    {
        VStack {
            if let image = qrImage
            {
                Image(decorative: image, scale: 1)
                    .interpolation(.none).resizable()
                    .frame(width: CGFloat(image.width * 8), height: CGFloat(image.height * 8))
                    .padding(32).background(.white)
            }
            Text("Or enter this code on the lead iPhone")
            Text(code).font(.title.monospaced()).textSelection(.enabled)
        }
        .padding()
    }
}
