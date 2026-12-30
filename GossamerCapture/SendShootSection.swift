import GossamerCore
import Network
import SwiftUI

struct SendShootSection: View
{
    @ObservedObject var model: CaptureModel
    @State private var browser: NWBrowser?
    @State private var computers: [String] = []
    @State private var computer = ""
    @State private var code = ""
    @State private var issue: String?

    var body: some View
    {
        Section("Send Shoot to Mac") {
            if model.part == .following
            {
                Toggle("Let the lead send my takes", isOn: $model.allowsTransfer)
                    .disabled(model.sending)
                Text("Only enable this for a trusted session. The lead chooses the Mac that receives your original recordings.")
            }
            else
            {
                Picker("Receiver", selection: $computer) {
                    Text("Choose a Mac").tag("")
                    ForEach(computers, id: \.self) { Text($0).tag($0) }
                }
                SecureField("Pairing code", text: $code)
                    .textInputAutocapitalization(.characters).autocorrectionDisabled()
                if let issue { Text(issue).foregroundStyle(.orange) }
                Text("Choose File → Receive Shoot on the Mac. Ask followers to allow sending in Session. Keep Capture open until every phone reports success.")
                Text("\(model.participatingPhones) of \(model.phones.count) connected followers allow sharing.")
                Button("Send Entire Shoot") {
                    model.sendShoot(to: computer, code: code.uppercased())
                }
                .disabled(!computers.contains(computer) || !ShootTransfer.valid(code.uppercased()) || model.transferring || model.hasTake)
            }
            if let status = model.transferStatus { Text(status) }
            if model.transferring
            {
                Button(model.part == .leading ? "Cancel Transfers" : "Cancel My Transfer", role: .destructive) {
                    model.cancelTransfer()
                }
            }
        }
        .onAppear { if model.part == .leading { browse() } }
        .onDisappear {
            browser?.cancel()
            browser = nil
        }
    }

    private func browse()
    {
        guard browser == nil else { return }
        let parameters = NWParameters.tcp
        parameters.includePeerToPeer = true
        let discovery = NWBrowser(for: .bonjour(type: ShootTransfer.service, domain: nil), using: parameters)
        discovery.browseResultsChangedHandler = { results, _ in
            let names: Set<String> = Set(results.compactMap { result in
                if case .service(let name, _, _, _) = result.endpoint { return name }
                return nil
            })
            Task { @MainActor in
                computers = names.sorted()
                if !names.contains(computer) { computer = "" }
            }
        }
        discovery.stateUpdateHandler = { state in
            if case .failed(let error) = state { Task { @MainActor in issue = error.localizedDescription } }
        }
        browser = discovery
        discovery.start(queue: .main)
    }
}
