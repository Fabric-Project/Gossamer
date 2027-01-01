import Foundation

/// What the main phone wants all to focus on and expose for: the middle of their pictures, as each sees it. None means that cameras follow the scene.
public struct Aim: Codable, Sendable, Equatable
{
    /// Another one means to focus again.
    public var id: UUID
    /// By how many stops pictures should be brighter than each phone would make them
    public var bias: Float

    public init(id: UUID = UUID(), bias: Float = 0)
    {
        self.id = id
        self.bias = bias
    }
}
