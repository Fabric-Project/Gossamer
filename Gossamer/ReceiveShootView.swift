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
                Text("On the lead iPhone, open Session, choose this Mac and enter this code. Keep Capture open on every phone.")
                Text(receiver.code).font(.title.monospaced()).textSelection(.enabled)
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
