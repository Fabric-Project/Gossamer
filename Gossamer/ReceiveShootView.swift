import CoreImage.CIFilterBuiltins
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

struct ReceiveShootView: View
{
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
                HStack {
                    PairingCode(code: receiver.code)
                    VStack(alignment: .leading) {
                        Text("Point the lead iPhone’s Gossamer camera at this code and tap Pair. Keep the code private.")
                        Text("For manual entry in Camera Roll")
                            .font(.caption).foregroundStyle(.secondary)
                        Text(receiver.code).font(.headline.monospaced()).textSelection(.enabled)
                        Button("Stop Receiving", role: .destructive, action: stop)
                    }
                }
            }
            else
            {
                Text("Choose where to save the original movies. Only share the pairing code with a trusted rig.")
                Button("Choose Folder…") { choosing = true }
            }
            if let folder
            {
                HStack {
                    Text(folder.path).lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary).textSelection(.enabled)
                    Spacer()
                    Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([folder]) }
                }
            }
            if let latestShoot
            {
                Button("Open Received Shoot in Finder") { NSWorkspace.shared.open(latestShoot) }
            }
            List(status.keys.sorted(), id: \.self) { key in
                LabeledContent(key, value: status[key] ?? "")
            }
        }
        .padding()
        .frame(minWidth: 520, minHeight: 460)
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
        if let image = qrImage
        {
            Image(decorative: image, scale: 1)
                .interpolation(.none).resizable()
                .frame(width: CGFloat(image.width * 6), height: CGFloat(image.height * 6))
                .padding(24).background(.white)
        }
    }
}
