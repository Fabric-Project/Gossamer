import Foundation

/// For a phone on its own
public final class NoLink: RigLink, @unchecked Sendable
{
    public let localID = UUID().uuidString
    public var received: (@Sendable (Data, String, Int64) -> Void)?
    public var changed: (@Sendable ([String]) -> Void)?
    public init() {}
    public func send(_ data: Data, to: String?, reliable: Bool) {}
}
