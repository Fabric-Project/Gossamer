import GossamerCore
import SwiftUI
import simd

struct EmptyScreen: View
{
    let session: Session

    var body: some View
    {
        VStack(spacing: 14) {
            Image(systemName: "photo.on.rectangle.angled").font(.system(size: 52)).foregroundStyle(.secondary)
            Text("Drop photos or a movie here").font(.title2.weight(.semibold))
            Text(
                "Use 50 or more photos of one place or thing, taken from all around it, that overlap a lot. Or walk around it slowly with a movie camera."
            )
            .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            Text("For a splat that moves, drop 3 or more movies of the same moment, from cameras that stand still. Leave their sound on.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            if let problem = session.movieProblem
            {
                Text(problem).foregroundStyle(.red).multilineTextAlignment(.center).frame(maxWidth: 380)
                Button("Make a Still Splat of Them Instead") { session.useAsPhotos() }.disabled(session.isReading)
            }
            if session.isReading
            {
                ReadingProgress(session: session).frame(width: 260)
            }
            else
            {
                Button("Choose Photos or Movie…") { session.choosePhotos() }.controlSize(.large).keyboardShortcut(.defaultAction)
                if !session.unreadable.isEmpty
                {
                    Text(
                        "Gossamer can't read \(session.unreadable.formatted(.list(type: .and).locale(Locale(identifier: "en")))). The file may be damaged, or show things in a way Gossamer doesn't know yet."
                    ).foregroundStyle(.red)
                }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
