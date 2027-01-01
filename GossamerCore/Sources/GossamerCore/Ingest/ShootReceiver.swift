import Foundation
import Network

@MainActor public final class ShootReceiver
{
    public let code: String
    private let uploadCode = ShootTransfer.newCode()
    let instance = UUID()
    private let pairingListener: NWListener?
    var pairingPort: NWEndpoint.Port? { pairingListener?.port }
    private let listener: NWListener
    private let root: URL
    private let verified: @MainActor (URL) -> Void
    private let report: @MainActor (String, String) -> Void
    private var jobs: [UUID: Task<Void, Never>] = [:]
    private var waiting: [UUID] = []
    private var receiving = 0
    private var slotWaiters: [UUID: Task<Void, Never>] = [:]
    private var phones = Set<UUID>()
    private var stopped = false
    private(set) var port: NWEndpoint.Port?

    public init(
        folder: URL, advertise: Bool = true, pairing: MacPairing? = nil, verified: @escaping @MainActor (URL) -> Void = { _ in },
        report: @escaping @MainActor (String, String) -> Void
    ) throws
    {
        root = folder
        self.report = report
        self.verified = verified
        code = pairing?.code ?? uploadCode
        listener = try NWListener(using: ShootChannel.parameters(uploadCode))
        pairingListener = try pairing.map { try NWListener(using: ShootChannel.parameters($0.code)) }
        if advertise
        {
            var record = NWTXTRecord(["instance": instance.uuidString, "trailer": "sha256"])
            if let pairing
            {
                record["pair"] = pairing.id.uuidString
                pairingListener?.service = .init(name: pairing.id.uuidString, type: MacPairing.service)
            }
            listener.service = .init(name: nil, type: ShootTransfer.service, txtRecord: record)
        }
        pairingListener?.newConnectionHandler = { [weak self] connection in
            Task { @MainActor in
                guard let self, !self.stopped, self.jobs.count < 64 else { connection.cancel(); return }
                self.reconnect(connection)
            }
        }
        pairingListener?.stateUpdateHandler = { [weak self] state in
            guard case .failed(let error) = state else { return }
            Task { @MainActor in self?.report("Pairing", error.localizedDescription) }
        }
        pairingListener?.start(queue: .main)
        listener.stateUpdateHandler = { [weak self] state in
            Task { @MainActor in
                guard let self, !self.stopped else { return }
                switch state
                {
                case .ready:
                    self.port = self.listener.port
                    ShootLog.note("Receiver ready on port \(self.port?.rawValue ?? 0)")
                    self.report("Receiver", "Ready")
                case .failed(let error), .waiting(let error):
                    ShootLog.note("Listener: \(error)")
                    self.report("Receiver", error.localizedDescription)
                default: break
                }
            }
        }
        listener.newConnectionHandler = { [weak self] connection in
            Task { @MainActor in
                guard let self, !self.stopped, self.jobs.count < 64 else { connection.cancel(); return }
                self.accept(connection)
            }
        }
        listener.start(queue: .main)
    }

    public func stop()
    {
        ShootLog.note("Receiver stopped")
        stopped = true
        listener.cancel()
        pairingListener?.cancel()
        for job in jobs.values { job.cancel() }
        for waiter in slotWaiters.values { waiter.cancel() }
    }

    // A Bonjour client can try several interfaces. A losing connection can be refused
    // before identifying itself even as the other connection delivers the entire shoot.
    nonisolated static func shouldReport(_ error: any Error, hasManifest: Bool) -> Bool
    {
        hasManifest || (error as? NWError) != .posix(.ECONNREFUSED)
    }

    // Keep pairing and control traffic responsive while two phones send movies.
    // Negative offsets refresh both channel timeouts without opening any files.
    private func waitForSlot(_ id: UUID, channel: ShootChannel, camera: String) async throws
    {
        waiting.append(id)
        defer {
            waiting.removeAll { $0 == id }
            wakeNext()
        }
        if receiving >= 2 || waiting.first != id { report(camera, "Queued") }
        while receiving >= 2 || waiting.first != id
        {
            try await channel.send(Int64(-1))
            // A release during the write already made room. Otherwise wake on release or heartbeat.
            if receiving < 2 && waiting.first == id { break }
            let heartbeat = Task<Void, Never> { try? await Task.sleep(for: .seconds(15)) }
            slotWaiters[id] = heartbeat
            await heartbeat.value
            slotWaiters[id] = nil
            try Task.checkCancellation()
        }
        try Task.checkCancellation()
        receiving += 1
    }

    private func wakeNext()
    {
        if receiving < 2, let first = waiting.first { slotWaiters[first]?.cancel() }
    }

    private func reconnect(_ connection: NWConnection)
    {
        let id = UUID()
        let channel = ShootChannel(connection, role: "Trusted lead")
        jobs[id] = Task {
            defer { channel.close(); jobs[id] = nil }
            do
            {
                try await withTaskCancellationHandler {
                    guard try await channel.receive(UUID.self) == instance, !stopped else { return }
                    try await channel.send(uploadCode)
                    _ = try await channel.receive(Bool.self)
                    if !stopped { report("Pairing", "Lead connected") }
                } onCancel: { channel.close() }
            }
            catch { channel.log("Reconnect failed") }
        }
    }

    private func accept(_ connection: NWConnection)
    {
        let id = UUID()
        let channel = ShootChannel(connection, role: "Receiver")
        jobs[id] = Task {
            defer { channel.close(); jobs[id] = nil }
            var label: String?
            do
            {
                try await withTaskCancellationHandler {
                    let manifest = try await channel.receive(ShootManifest.self)
                    if let pairing = manifest.pairing, manifest.movies.isEmpty
                    {
                        try await channel.send(pairing)
                        _ = try await channel.receive(Bool.self)
                        if !stopped { report("Pairing", "iPhone paired") }
                        return
                    }
                    let camera = "\(manifest.name.prefix(40)) · \(manifest.phone.uuidString.prefix(6))"
                    label = camera
                    channel.log("Received manifest for \(manifest.movies.count) recordings")
                    guard phones.insert(manifest.phone).inserted else { throw ShootError("Phone already connected.") }
                    defer { phones.remove(manifest.phone) }
                    if manifest.canQueue == true
                    {
                        try await waitForSlot(id, channel: channel, camera: camera)
                    }
                    else { receiving += 1 }
                    defer { receiving -= 1; wakeNext() }
                    report(camera, "Receiving \(manifest.movies.count) takes…")
                    let folder = try await ShootTransfer.receive(manifest, into: root, over: channel) { [weak self] message in
                        Task { @MainActor in
                            guard let self, self.jobs[id] != nil, !self.stopped else { return }
                            self.report(camera, message)
                        }
                    }
                    guard !stopped else { return }
                    verified(folder)
                    report(camera, "Verified \(manifest.movies.count) recordings")
                } onCancel: { channel.close() }
            }
            catch
            {
                guard !stopped else { return }
                guard Self.shouldReport(error, hasManifest: label != nil) else
                {
                    channel.log("Connection refused before manifest. No recording associated with this attempt.")
                    return
                }
                channel.log("Receive failed: \(ShootLog.describe(error))")
                report(label ?? "Connection", error.localizedDescription)
            }
        }
    }
}
