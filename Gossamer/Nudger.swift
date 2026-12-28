import GossamerCore
import SwiftUI

/// Moves the selected movie by single frames, for a camera that started a little early or late.
struct Nudger: View
{
    let session: Session, movies: MovieSet, movie: Int

    var body: some View
    {
        let frames = movies.nudges[movie]
        HStack(spacing: 6) {
            Text(movies.movies[movie].lastPathComponent).lineLimit(1).truncationMode(.middle).frame(maxWidth: 160, alignment: .trailing)
            Button("One Frame Earlier", systemImage: "chevron.left") { session.nudge(movie, by: -1) }
                .keyboardShortcut(",", modifiers: []).help("One frame earlier (,)")
            Text(frames == 0 ? "in time" : "\(frames > 0 ? "+" : "−")\(abs(frames)) frame\(abs(frames) == 1 ? "" : "s")")
                .monospacedDigit().foregroundStyle(frames == 0 ? .secondary : .primary).frame(minWidth: 66)
            Button("One Frame Later", systemImage: "chevron.right") { session.nudge(movie, by: 1) }
                .keyboardShortcut(".", modifiers: []).help("One frame later (.)")
        }
        .labelStyle(.iconOnly).controlSize(.small)
    }
}
