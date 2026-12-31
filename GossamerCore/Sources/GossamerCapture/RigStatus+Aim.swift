import Foundation

extension RigStatus
{
    /// Whether it has yet to focus and expose as wished. Never true for phones with an app that can't tell.
    public func isSettling(for wish: Aim?) -> Bool
    {
        isAiming.map { $0 || aim != wish } ?? false
    }

    /// Whether a take could start now, as far as this phone is concerned
    public func isReady(for wish: Aim?) -> Bool
    {
        activity == .ready && clockError != nil && !isSettling(for: wish)
    }
}
