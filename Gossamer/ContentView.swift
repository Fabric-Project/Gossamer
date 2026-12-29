import GossamerCore
import SwiftUI
import simd

struct ContentView: View
{
    @Bindable var session: Session

    var body: some View
    {
        Group {
            if session.photos.isEmpty { EmptyScreen(session: session) } else { MainScreen(session: session) }
        }
        .disabled(session.draft != nil).accessibilityHidden(session.draft != nil)
        .overlay {
            if let draft = session.draft { ImportScreen(session: session, draft: draft) }
        }
        .frame(minWidth: 820, minHeight: 560)
        .dropDestination(for: URL.self) { urls, _ in
            guard !session.isWorking else
            {
                return false
            }
            session.add(urls)
            return true
        }
        .alert(
            "The splat could not be exported",
            isPresented: .init(get: { session.exportError != nil }, set: { if !$0 { session.exportError = nil } })
        ) {
        } message: {
            Text(session.exportError ?? "")
        }
    }
}
