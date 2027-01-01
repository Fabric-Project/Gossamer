import Foundation

/// How one phone is doing.
public struct RigStatus: Codable, Sendable, Equatable
{
    public var name: String
    public var activity = Activity.preparing
    /// The take that it is in, or the last one that it saved
    public var take: UUID?
    public var transfer: String?
    /// Only the current session may request recordings. Nil until the owner opts in.
    public var sharesShoot: UUID?
    public var isSending: Bool?
    public var cleanupOffer: CleanupOffer?
    public var cleanupResult: String?
    public var isCleaning: Bool?
    /// What it focused on and exposed for last, and whether it still does. Nil from apps that can't.
    public var aim: Aim?
    public var isAiming: Bool?
    /// By how many nanoseconds its idea of the main phone's clock may be wrong. Nil if it doesn't know it yet.
    public var clockError: Int64?
    public var freeBytes: Int64 = 0
    /// From 0 to 1
    public var battery: Float?
    public var droppedFrames = 0
    /// What a person should know, such as that the phone is hot
    public var note: String?
    public init(name: String)
    {
        self.name = name
    }
}
