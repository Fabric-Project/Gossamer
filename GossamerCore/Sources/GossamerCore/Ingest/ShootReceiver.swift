import Foundation
import Network

@MainActor public final class ShootReceiver
{
    public let code = ShootTransfer.newCode()
    private let listener: NWListener
    private let root: URL
    private let verified: @MainActor (URL) -> Void
    private let report: @MainActor (String, String) -> Void
    private var jobs: [UUID: Task<Void, Never>] = [:]
    private var phones = Set<UUID>()
    private var stopped = false
    private(set) var port: NWEndpoint.Port?

    public init(
        folder: URL, advertise: Bool = true, verified: @escaping @MainActor (URL) -> Void = { _ in },
        report: @escaping @MainActor (String, String) -> Void
    ) throws
    {
        root = folder
        self.report = report
        self.verified = verified
        listener = try NWListener(using: ShootChannel.parameters(code))
        if advertise { listener.service = .init(name: nil, type: ShootTransfer.service) }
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
                guard let self, !self.stopped, self.jobs.count < 8 else { connection.cancel(); return }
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
        for job in jobs.values { job.cancel() }
    }

    // A Bonjour client can try several interfaces. A losing connection can be refused
    // before identifying itself even as the other connection delivers the entire shoot.
    nonisolated static func shouldReport(_ error: any Error, hasManifest: Bool) -> Bool
    {
        hasManifest || (error as? NWError) != .posix(.ECONNREFUSED)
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
