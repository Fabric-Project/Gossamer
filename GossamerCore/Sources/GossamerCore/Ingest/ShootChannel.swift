import Foundation
import Network
import Security
import os

enum ShootLog
{
    private static let logger = Logger(subsystem: "graphics.fabric.gossamer", category: "ingest")

    // Keep pairing codes, file paths and device names out of public logs.
    static func note(_ message: String)
    {
        logger.notice("[ingest] \(message, privacy: .public)")
    }

    static func describe(_ error: any Error) -> String
    {
        if let network = error as? NWError { return network.debugDescription }
        let failure = error as NSError
        return "\(failure.domain) \(failure.code)"
    }
}

/// One connection per phone. Length-prefixed JSON control frames alternate with exact-length movie payloads.
final class ShootChannel: Sendable
{
    private let connection: NWConnection
    private let timeout: DispatchSourceTimer

    static func parameters(_ code: String) -> NWParameters
    {
        let tls = NWProtocolTLS.Options()
        let options = tls.securityProtocolOptions
        // Each connection must authenticate with the current receiver code.
        sec_protocol_options_set_tls_resumption_enabled(options, false)
        sec_protocol_options_set_tls_tickets_enabled(options, false)
        let key = Array(code.utf8).withUnsafeBytes { DispatchData(bytes: $0) }
        let identity = Array("Gossamer Ingest 1".utf8).withUnsafeBytes { DispatchData(bytes: $0) }
        sec_protocol_options_add_pre_shared_key(options, key as __DispatchData, identity as __DispatchData)
        sec_protocol_options_append_tls_ciphersuite(options, tls_ciphersuite_t(rawValue: UInt16(TLS_PSK_WITH_AES_128_GCM_SHA256))!)
        sec_protocol_options_set_max_tls_protocol_version(options, .TLSv12)
        let parameters = NWParameters(tls: tls)
        parameters.includePeerToPeer = true
        return parameters
    }

    private let tag: String

    func log(_ message: String)
    {
        ShootLog.note("\(tag) · \(message)")
    }

    init(_ connection: NWConnection, role: String)
    {
        let tag = "\(role) \(UUID().uuidString.prefix(6))"
        self.tag = tag
        ShootLog.note("\(tag) · Starting TLS")
        self.connection = connection
        let queue = DispatchQueue(label: "graphics.fabric.gossamer.ingest")
        timeout = DispatchSource.makeTimerSource(queue: queue)
        timeout.setEventHandler {
            ShootLog.note("\(tag) · Transfer timed out")
            connection.cancel()
        }
        timeout.schedule(deadline: .now() + 30)
        timeout.resume()
        // TLS authentication failures can enter waiting instead of failed. Retrying
        // the same key cannot resolve that, so unblock outstanding reads and writes.
        connection.stateUpdateHandler = { [weak connection] state in
            switch state
            {
            case .ready: ShootLog.note("\(tag) · TLS ready")
            case .failed(let error): ShootLog.note("\(tag) · Failed: \(error)")
            case .waiting(let error):
                ShootLog.note("\(tag) · Waiting: \(error)")
                if case .tls = error { connection?.cancel() }
            default: break
            }
        }
        queue.asyncAfter(deadline: .now() + 25) { [weak connection] in
            guard let connection, connection.state != .ready else { return }
            connection.cancel()
        }
        connection.start(queue: queue)
    }

    func close()
    {
        timeout.cancel()
        connection.cancel()
    }

    func write(_ data: Data) async throws
    {
        try Task.checkCancellation()
        timeout.schedule(deadline: .now() + 120)
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            connection.send(content: data, completion: .contentProcessed { error in
                if let error { done.resume(throwing: error) } else { done.resume() }
            })
        }
    }

    func read(_ count: Int) async throws -> Data
    {
        try Task.checkCancellation()
        timeout.schedule(deadline: .now() + 120)
        return try await withCheckedThrowingContinuation { done in
            connection.receive(minimumIncompleteLength: count, maximumLength: count) { data, _, _, error in
                if let error { done.resume(throwing: error) }
                else if let data, data.count == count { done.resume(returning: data) }
                else { done.resume(throwing: ShootError("Transfer interrupted. Check the code and retry.")) }
            }
        }
    }

    func send<Value: Encodable>(_ value: Value) async throws
    {
        let data = try JSONEncoder().encode(value)
        guard data.count <= 1 << 20 else { throw ShootError("Manifest too large.") }
        let header = withUnsafeBytes(of: UInt32(data.count).bigEndian) { Data($0) }
        try await write(header + data)
    }

    func receive<Value: Decodable>(_ type: Value.Type) async throws -> Value
    {
        let size = try await read(4).reduce(0) { ($0 << 8) | Int($1) }
        guard (1...1 << 20).contains(size) else { throw ShootError("Invalid message length.") }
        return try JSONDecoder().decode(type, from: await read(size))
    }
}
