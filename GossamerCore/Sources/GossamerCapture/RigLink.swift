import Foundation

/// Carries messages between phones that found each other. Calls back on any thread.
public protocol RigLink: AnyObject, Sendable
{
    /// The key by which the lead lists this phone in its roster.
    var localID: String { get }
    /// A nil destination sends to all direct peers. Busy links may drop clock samples.
    func send(_ data: Data, to: String?, reliable: Bool)
    var received: (@Sendable (_ data: Data, _ from: String, _ at: Int64) -> Void)? { get set }
    /// Everyone connected
    var changed: (@Sendable ([String]) -> Void)? { get set }
}
