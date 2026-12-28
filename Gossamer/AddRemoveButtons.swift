import GossamerCore
import SwiftUI
import simd

/// To put in more pictures or take them out, in the bar above them.
struct AddRemoveButtons: View
{
    let session: Session

    var body: some View
    {
        let what = session.movies == nil ? "photos" : "movies"
        HStack(spacing: 6) {
            Button("Add…", systemImage: "plus") { session.choosePhotos() }.help(
                session.movies == nil ? "Add photos or a movie (⌘O)" : "Add movies of the same moment (⌘O)")
            Button("Remove All", systemImage: "trash") { session.startOver() }.help("Remove all \(what)")
        }
        .controlSize(.small).disabled(session.isReading)
    }
}
