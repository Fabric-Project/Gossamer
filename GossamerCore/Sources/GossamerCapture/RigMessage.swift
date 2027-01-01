import Foundation

public enum ShootCommand: Codable, Sendable, Equatable
{
    case send(shoot: UUID, receiver: String, code: String, sessionName: String? = nil, streaming: Bool? = nil)
    case clearVerified(phone: String, offer: CleanupOffer)
    case cancel
}

enum RigMessage: Codable, Equatable
{
    /// Asks for the time. Carries when, so that the answer needs no list of open questions.
    case ask(sent: Int64)
    case tell(sent: Int64, received: Int64, replied: Int64)
    /// How things should be, repeated every second: a lost message does no harm.
    case plan(Take?, RigSettings, Aim?)
    case status(RigStatus)
    /// How all followers are doing, by the names of their links. They only listen to the main phone, so it passes that on.
    case phones([String: RigStatus])
    case transfer(ShootCommand)
}
