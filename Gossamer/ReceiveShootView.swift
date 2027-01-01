import CoreImage.CIFilterBuiltins
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

struct ReceiveShootView: View
{
    @AppStorage("allowRememberedLeads") private var allowRememberedLeads = false
    @State private var showPairingCode = false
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
                if !allowRememberedLeads || showPairingCode
                {
                    HStack {
                        PairingCode(code: receiver.code)
                        VStack(alignment: .leading) {
                            Text("Scan with the lead iPhone’s Gossamer camera or enter this code in Camera Roll.")
                            Text(receiver.code).font(.headline.monospaced()).textSelection(.enabled)
                            if allowRememberedLeads
                            {
                                Text("Keep this reusable code private. On the lead, choose Remember This Mac after pairing.")
                            }
                        }
                    }
                }
                if allowRememberedLeads
                {
                    Button(showPairingCode ? "Hide Pairing Code" : "Pair Another Lead") { showPairingCode.toggle() }
                }
                Button("Stop Receiving", role: .destructive, action: stop)
            }
            else
            {
                Text("Choose where to save the original movies. Only share the pairing code with a trusted rig.")
                Toggle("Allow remembered leads", isOn: $allowRememberedLeads)
                if allowRememberedLeads
                {
                    Text("Remembered leads reconnect when you choose a folder. Reset the code to revoke access for all leads.")
                    Button("Reset Pairing Code", role: .destructive) {
                        do
                        {
                            try DeviceCredential.receiverIdentity.forget()
                            status["Pairing"] = "Previous code revoked"
                        }
                        catch { status["Pairing"] = error.localizedDescription }
                    }
                }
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
                var pairing: MacPairing?
                if allowRememberedLeads
                {
                    pairing = try MacPairing.load(from: .receiverIdentity)
                    if pairing == nil
                    {
                        let new = MacPairing(id: UUID(), code: ShootTransfer.newCode())
                        try new.save(to: .receiverIdentity)
                        pairing = new
                        showPairingCode = true
                    }
                }
                receiver = try ShootReceiver(folder: directory, pairing: pairing, verified: { latestShoot = $0 }) { name, message in
                    status[name] = message
                }
            }
            catch { status["Receiver"] = error.localizedDescription }
        }
        .onDisappear(perform: stop)
    }

    private func stop()
    {
        showPairingCode = false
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
