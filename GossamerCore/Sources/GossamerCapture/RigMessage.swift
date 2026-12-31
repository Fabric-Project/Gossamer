import Foundation

public enum ShootCommand: Codable, Sendable, Equatable
{
    case send(shoot: UUID, receiver: String, code: String, sessionName: String? = nil)
    case cancel
}

enum RigMessage: Codable, Equatable
{
    /// Asks for the time. Carries when, so that the answer needs no list of open questions.
    case ask(sent: Int64)
    case tell(sent: Int64, received: Int64, replied: Int64)
    /// How things should be, repeated every second: a lost message does no harm.
    case plan(Take?, RigSettings)
    case status(RigStatus)
    case transfer(ShootCommand)
}
