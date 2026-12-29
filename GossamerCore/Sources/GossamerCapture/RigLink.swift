import Foundation

/// Carries messages between phones that found each other. Calls back on any thread.
public protocol RigLink: AnyObject, Sendable
{
    /// To everyone without a name in `to`. Unreliable messages may get lost, but never wait for others.
    func send(_ data: Data, to: String?, reliable: Bool)
    var received: (@Sendable (_ data: Data, _ from: String, _ at: Int64) -> Void)? { get set }
    /// Everyone connected
    var changed: (@Sendable ([String]) -> Void)? { get set }
}
