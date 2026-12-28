import GossamerCore
import SwiftUI

/// What was dropped, and how to use it, until someone confirms it.
@MainActor @Observable final class ImportDraft
{
    let items: [URL]
    private(set) var check: ImportCheck?
    private(set) var lineUp = LineUp.checking
    /// What someone chose. Until then, it goes by what works.
    var chosenKind: SplatKind?
    var lens = LensKind.automatic
    /// How many frames to take of each movie, or nil to go by how far the camera moves.
    var frames: Int?
    /// Whether all cameras started together, so that nothing else has to tell when.
    var startedTogether = false
    {
        didSet
        {
            if startedTogether != oldValue
            {
                lineUpMovies()
            }
        }
    }
    @ObservationIgnored private var work: Task<Void, Never>?

    /// With the choices of `other`, if there is one
    init(_ items: [URL], like other: ImportDraft? = nil)
    {
        self.items = items
        if let other
        {
            chosenKind = other.chosenKind
            lens = other.lens
            frames = other.frames
            startedTogether = other.startedTogether
        }
        work = Task {
            let found = await Task.detached { ImportCheck(items) }.value
            guard !Task.isCancelled else
            {
                return
            }
            check = found
            lineUpMovies()
        }
    }

    func stop()
    {
        work?.cancel()
    }

    var kind: SplatKind
    {
        guard obstacle(to: .moving) == nil else
        {
            return .still
        }
        if let chosenKind
        {
            return chosenKind
        }
        if case .failed = lineUp
        {
            return .still
        }
        return .moving
    }

    func obstacle(to kind: SplatKind) -> String?
    {
        check.map { $0.obstacle(to: kind) } ?? "Looking at the files…"
    }

    var canContinue: Bool
    {
        guard obstacle(to: kind) == nil else
        {
            return false
        }
        return kind == .still || lineUp.movies != nil
    }

    private func lineUpMovies()
    {
        guard let check, check.obstacle(to: .moving) == nil else
        {
            return
        }
        work?.cancel()
        lineUp = .checking
        let urls = check.movies.map(\.url)
        let clock: MovieSet.Clock? = startedTogether ? .firstFrames : nil
        work = Task {
            let result = await Task.detached { () -> LineUp in
                do
                {
                    let set = try MovieSet(urls, by: clock)
                    return .done(set, try set.stills(at: 0))
                }
                catch
                {
                    return .failed(error.localizedDescription)
                }
            }.value
            if !Task.isCancelled
            {
                lineUp = result
            }
        }
    }
}
