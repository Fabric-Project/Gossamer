import Foundation

extension RigStatus
{
    public enum Activity: String, Codable, Sendable { case preparing, ready, armed, recording, saving, failed }
}
