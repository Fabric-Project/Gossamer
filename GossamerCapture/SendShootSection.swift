import GossamerCapture
import GossamerCore
import SwiftUI
import VisionKit

struct SendShootSection: View
{
    @ObservedObject var model: CaptureModel
    @State private var selected = ""
    @State private var code = ""
    @State private var scanning = false
    @State private var scannerFailed = false

    private var receiver: String
    {
        if model.receivers.count == 1 { return model.receivers.first ?? "" }
        return model.receivers.contains(selected) ? selected : ""
    }

    var body: some View
    {
        Section("Mac") {
            if let status = model.transferStatus { Text(status) }
            if model.transferring
            {
                Button("Cancel Transfers", role: .destructive, action: model.cancelTransfer)
            }
            else if let mac = model.pairedMac
            {
                if model.part == .leading
                {
                    let count = model.recordingCount
                    Button("Send Shoot to Mac", action: model.sendShoot)
                        .disabled(model.hasTake || model.isBusy || (count == 0 && model.participatingPhones == 0))
                    Text("\(mac) · Current session · \(count) local recordings")
                    if !model.phones.isEmpty
                    {
                        Text("\(model.participatingPhones) of \(model.phones.count) followers allow sending in Session.")
                    }
                }
                else
                {
                    Text("Paired with \(mac). Start a session before recording the takes you want to send.")
                    Button("Start Session") { model.lead(SessionName.suggestion) }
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
                        if !scannerFailed && DataScannerViewController.isSupported && DataScannerViewController.isAvailable
                        {
                            Button("Scan Mac QR Code") {
                                selected = receiver
                                scanning = true
                            }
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
                if let issue = model.pairingIssue { Text(issue).foregroundStyle(.orange) }
            }
        }
        .onAppear(perform: model.browseReceivers)
        .sheet(isPresented: $scanning) {
            NavigationStack {
                PairingScanner { result in
                    scanning = false
                    if let result { model.pair(selected, code: result) }
                    else { scannerFailed = true }
                }
                .navigationTitle("Scan the QR code on your Mac")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("Cancel") { scanning = false } }
                }
            }
        }
    }
}

private struct PairingScanner: UIViewControllerRepresentable
{
    let completion: (String?) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(completion) }

    func makeUIViewController(context: Context) -> DataScannerViewController
    {
        let scanner = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])])
        scanner.delegate = context.coordinator
        do { try scanner.startScanning() }
        catch { Task { @MainActor in context.coordinator.finish(nil) } }
        return scanner
    }

    func updateUIViewController(_ scanner: DataScannerViewController, context: Context) {}

    static func dismantleUIViewController(_ scanner: DataScannerViewController, coordinator: Coordinator)
    {
        scanner.stopScanning()
    }

    @MainActor final class Coordinator: NSObject, DataScannerViewControllerDelegate
    {
        private var completion: ((String?) -> Void)?
        init(_ completion: @escaping (String?) -> Void) { self.completion = completion }

        func finish(_ code: String?)
        {
            completion?(code)
            completion = nil
        }

        func dataScanner(_ scanner: DataScannerViewController, didAdd items: [RecognizedItem], allItems: [RecognizedItem])
        {
            for case .barcode(let barcode) in items
            {
                if let payload = barcode.payloadStringValue, let code = ShootTransfer.scannedCode(payload)
                {
                    scanner.stopScanning()
                    finish(code)
                    return
                }
            }
        }

        func dataScanner(_ scanner: DataScannerViewController, becameUnavailableWithError error: DataScannerViewController.ScanningUnavailable)
        {
            finish(nil)
        }
    }
}
