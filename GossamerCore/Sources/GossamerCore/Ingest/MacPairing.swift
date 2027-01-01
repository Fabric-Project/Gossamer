import Foundation
import Network

/// Only the lead knows the pairing key. The other phones receive a short-lived upload code.
public struct MacPairing: Codable, Sendable
{
    public static let service = "_goss-pair._tcp"
    public let id: UUID
    public let code: String

    public init(id: UUID, code: String)
    {
        self.id = id
        self.code = code
    }

    public static func load(from item: DeviceCredential) throws -> Self?
    {
        guard let data = try item.read() else { return nil }
        let pairing = try JSONDecoder().decode(Self.self, from: data)
        guard ShootTransfer.valid(pairing.code) else { throw ShootError("Invalid saved pairing.") }
        return pairing
    }

    public func save(to item: DeviceCredential) throws
    {
        try item.save(JSONEncoder().encode(self))
    }

    public func reconnect(instance: UUID) async throws -> String
    {
        let endpoint = NWEndpoint.service(name: id.uuidString, type: Self.service, domain: "local.", interface: nil)
        return try await reconnect(to: endpoint, instance: instance)
    }

    func reconnect(to endpoint: NWEndpoint, instance: UUID) async throws -> String
    {
        guard ShootTransfer.valid(code) else { throw ShootError("Invalid pairing code.") }
        let channel = ShootChannel(NWConnection(to: endpoint, using: ShootChannel.parameters(code)), role: "Reconnect")
        defer { channel.close() }
        return try await withTaskCancellationHandler {
            try await channel.send(instance)
            let upload = try await channel.receive(String.self)
            guard ShootTransfer.valid(upload) else { throw ShootError("Invalid upload code.") }
            try await channel.send(true)
            return upload
        } onCancel: { channel.close() }
    }
}
