import Foundation

/// A follower offers one verified batch. The lead can only echo the offer, never supply paths.
public struct CleanupOffer: Codable, Sendable, Equatable
{
    public let shoot: UUID
    public let count: Int
    private let authorization: UUID

    public init?(shoot: UUID, recordings: [SavedRecording], authorization: UUID?)
    {
        guard let authorization, !recordings.isEmpty, recordings.allSatisfy(\.verified) else { return nil }
        self.shoot = shoot
        self.count = recordings.count
        self.authorization = authorization
    }
}
