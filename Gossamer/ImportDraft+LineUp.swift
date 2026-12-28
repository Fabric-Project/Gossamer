import GossamerCore

extension ImportDraft
{
    /// Whether movies can be put on one clock. `done` has a frame of each.
    enum LineUp: Sendable
    {
        case checking
        case done(MovieSet, [PhotoInfo])
        case failed(String)

        var movies: MovieSet? { if case .done(let movies, _) = self { movies } else { nil } }
    }
}
