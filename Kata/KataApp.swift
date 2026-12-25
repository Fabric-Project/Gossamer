import SwiftUI

@main
struct KataApp: App {
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate
    @State private var session = Session()

    var body: some Scene {
        Window("Kata", id: "main") {
            ContentView(session: session)
                .onAppear { delegate.session = session }
        }
        .defaultSize(width: 1100, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Photos…") { session.choosePhotos() }.keyboardShortcut("o").disabled(session.isWorking)
                Button("Export Splat…") { session.export() }.keyboardShortcut("e").disabled(!session.isFinished)
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var session: Session?

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let session, session.wouldLoseWork else { return .terminateNow }
        return session.confirmLosingWork(action: "Quit") ? .terminateNow : .terminateCancel
    }
}
