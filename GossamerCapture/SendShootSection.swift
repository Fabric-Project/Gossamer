import GossamerCapture
import GossamerCore
import SwiftUI

struct SendShootSection: View
{
    @ObservedObject var model: CaptureModel
    @State private var selected = ""
    @State private var code = ""
    @State private var confirmPartial = false

    private var receiver: String
    {
        if model.receivers.count == 1 { return model.receivers.first ?? "" }
        return model.receivers.contains(selected) ? selected : ""
    }

    var body: some View
    {
        Section("Mac") {
            if let status = model.transferStatus { Text(status) }
            if model.part == .leading, model.pairedMac != nil || model.transferring
            {
                ForEach(model.phones, id: \.id) { phone in
                    LabeledContent(phone.status.name, value: phone.status.transfer ?? "Waiting for status…")
                }
            }
            if model.transferring
            {
                Button("Cancel Transfers", role: .destructive, action: model.cancelTransfer)
            }
            else if let mac = model.pairedMac
            {
                if model.part == .leading
                {
                    let count = model.recordingCount
                    Button("Send Shoot to Mac") {
                        if model.participatingPhones < model.phones.count { confirmPartial = true }
                        else { model.sendShoot() }
                    }
                    .disabled(!model.seesPairedMac || model.hasTake || model.isBusy || model.followersSaving || (count == 0 && model.participatingPhones == 0))
                    Text("\(mac) · Current session · \(count) local recordings")
                    if !model.phones.isEmpty
                    {
                        if model.followersSaving { Text("Waiting for followers to finish saving…") }
                        if model.participatingPhones < model.phones.count
                        {
                            Text("On each missing iPhone, open Session and enable “Let the lead send my takes”.")
                        }
                    }
                }
                else
                {
                    Text("Paired with \(mac). Open a saved session below to send this iPhone’s takes, or start a new session.")
                    Button("Start Session") { model.lead(SessionName.suggestion) }
                }
                if !model.seesPairedMac
                {
                    Text("Looking for \(mac)… Keep File → Receive Shoot open there.").foregroundStyle(.orange)
                }
                if let pairing = model.currentPairing
                {
                    if model.rememberedMac?.id == pairing.id
                    {
                        Text("This iPhone reconnects when Receive Shoot opens on this Mac.")
                    }
                    else
                    {
                        Button("Remember This Mac", action: model.rememberMac)
                    }
                }
                else
                {
                    Text("To reconnect automatically, enable “Allow remembered leads” on the Mac before choosing a folder.")
                }
                Button("Unpair", action: model.unpair)
            }
            else if model.pairing != nil
            {
                ProgressView("Pairing…")
                Button("Cancel", action: model.unpair)
            }
            else
            {
                if model.receivers.isEmpty
                {
                    Text("To send a shoot, open File → Receive Shoot on your Mac.")
                }
                else
                {
                    if model.receivers.count > 1
                    {
                        Picker("Receiver", selection: $selected) {
                            Text("Choose a Mac").tag("")
                            ForEach(model.receivers, id: \.self) { Text($0).tag($0) }
                        }
                    }
                    else { Text(receiver) }
                    if !receiver.isEmpty
                    {
                        Button("Scan with Camera") {
                            model.scanReceiver = receiver
                            model.showsCameraRoll = false
                        }
                        DisclosureGroup("Enter Pairing Code") {
                            SecureField("Code from Mac", text: $code)
                                .textInputAutocapitalization(.characters).autocorrectionDisabled()
                            Button("Pair") {
                                model.pair(receiver, code: code.uppercased())
                                code = ""
                            }
                            .disabled(!ShootTransfer.valid(code.uppercased()))
                        }
                    }
                }
            }
            if model.rememberedMac != nil, !model.transferring
            {
                Button("Forget Saved Mac", role: .destructive, action: model.forgetMac)
            }
            if let issue = model.pairingIssue { Text(issue).foregroundStyle(.orange) }
        }
        .onAppear(perform: model.browseReceivers)
        .confirmationDialog("Send without some followers?", isPresented: $confirmPartial, titleVisibility: .visible) {
            Button("Send Available Recordings", action: model.sendShoot)
        } message: {
            Text("Only \(model.participatingPhones) of \(model.phones.count) connected followers allow sending.")
        }
    }
}
