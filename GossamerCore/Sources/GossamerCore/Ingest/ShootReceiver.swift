import Foundation
import Network

@MainActor public final class ShootReceiver
{
    public let code = ShootTransfer.newCode()
    private let listener: NWListener
    private let root: URL
    private let report: @MainActor (String, String) -> Void
    private var jobs: [UUID: Task<Void, Never>] = [:]
    private var phones = Set<UUID>()
    private var stopped = false
    private(set) var port: NWEndpoint.Port?

    public init(folder: URL, advertise: Bool = true, report: @escaping @MainActor (String, String) -> Void) throws
    {
        root = folder
        self.report = report
        listener = try NWListener(using: ShootChannel.parameters(code))
        if advertise { listener.service = .init(name: nil, type: ShootTransfer.service) }
        listener.stateUpdateHandler = { [weak self] state in
            Task { @MainActor in
                guard let self, !self.stopped else { return }
                switch state
                {
                case .ready:
                    self.port = self.listener.port
                    self.report("Receiver", "Ready")
                case .failed(let error), .waiting(let error): self.report("Receiver", error.localizedDescription)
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
        stopped = true
        listener.cancel()
        for job in jobs.values { job.cancel() }
    }

    private func accept(_ connection: NWConnection)
    {
        let id = UUID()
        let channel = ShootChannel(connection)
        jobs[id] = Task {
            defer { channel.close(); jobs[id] = nil }
            var label = "Connection"
            do
            {
                try await withTaskCancellationHandler {
                    let manifest = try await channel.receive(ShootManifest.self)
                    guard phones.insert(manifest.phone).inserted else { throw ShootError("Phone already connected.") }
                    defer { phones.remove(manifest.phone) }
                    let camera = "\(manifest.name.prefix(40)) · \(manifest.phone.uuidString.prefix(6))"
                    label = camera
                    report(camera, "Receiving \(manifest.movies.count) takes…")
                    try await ShootTransfer.receive(manifest, into: root, over: channel) { [weak self] message in
                        Task { @MainActor in
                            guard let self, self.jobs[id] != nil, !self.stopped else { return }
                            self.report(camera, message)
                        }
                    }
                    report(camera, "Verified \(manifest.movies.count) recordings")
                } onCancel: { channel.close() }
            }
            catch { if !stopped { report(label, error.localizedDescription) } }
        }
    }
}
