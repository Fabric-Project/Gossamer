import Foundation

/// Remembers how many takes each session has, also after the app was closed.
public struct TakeCounter
{
    private static let key = "takesOfSessions"
    private let store: UserDefaults

    public init(store: UserDefaults = .standard)
    {
        self.store = store
    }

    public func next(in session: String) -> Take.Label
    {
        Take.Label(session: session, number: (counts[TakeFileName.sessionWords(session)] ?? 0) + 1)
    }

    /// Followers count too, so any of the phones can lead the next time.
    public func heard(_ label: Take.Label)
    {
        let name = TakeFileName.sessionWords(label.session)
        var counts = counts
        counts[name] = max(counts[name] ?? 0, label.number)
        store.set(counts, forKey: Self.key)
    }

    private var counts: [String: Int] { store.dictionary(forKey: Self.key) as? [String: Int] ?? [:] }
}
