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
            AddMenu(session: session)
            Button("Remove All", systemImage: "trash") { session.startOver() }.help("Remove all \(what)")
        }
        .controlSize(.small).disabled(session.isReading)
    }
}
