import GossamerCore
import SwiftUI
import simd

struct ContentView: View
{
    @Bindable var session: Session
    @State private var width = 0.0

    var body: some View
    {
        Group {
            if session.photos.isEmpty
            {
                VStack(spacing: 0) {
                    PathBar(session: session, hasScene: false)
                    EmptyScreen(session: session)
                }
                .toolbar {
                    StatusToolbar(session: session, room: width - 300)
                    RunToolbar(session: session, placement: .navigation)
                }
            }
            else
            {
                MainScreen(session: session)
            }
        }
        .disabled(session.draft != nil).accessibilityHidden(session.draft != nil)
        .overlay {
            if let draft = session.draft { importing(draft) }
        }
        .frame(minWidth: 820, minHeight: 560)
        .toolbar(removing: .title)
        .onGeometryChange(for: Double.self) { $0.size.width } action: { width = $0 }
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

    private func importing(_ draft: ImportDraft) -> some View
    {
        VStack(spacing: 0) {
            PathBar(session: session, hasScene: false)
            ImportScreen(session: session, draft: draft)
        }
    }
}
