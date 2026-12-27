import Sparkle
import SwiftUI

@main
struct GossamerApp: App {
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate
    @State private var session = Session()
    private let updates = SPUStandardUpdaterController(startingUpdater: true, updaterDelegate: nil, userDriverDelegate: nil)

    var body: some Scene {
        Window("Gossamer", id: "main") {
            ContentView(session: session)
                .onAppear { delegate.session = session }
        }
        .defaultSize(width: 1240, height: 860)
        .commands {
            CommandGroup(after: .appInfo) { CheckForUpdates(updates.updater) }
            CommandGroup(replacing: .newItem) {
                Button("Open Photos or Movie…") { session.choosePhotos() }.keyboardShortcut("o").disabled(session.isWorking)
                Button("Export Splat…") { session.export() }.keyboardShortcut("e").disabled(!session.isFinished)
            }
            CommandGroup(before: .toolbar) {
                Toggle("Show Cameras", isOn: $session.showsCameras).keyboardShortcut("k").disabled(!session.hasCameras)
                Button("Show Everything") { session.viewport.overview() }.keyboardShortcut("0").disabled(!session.hasCameras)
                Button("Next Photo") { session.step(1) }.keyboardShortcut(.rightArrow, modifiers: .command).disabled(session.photos.isEmpty)
                Button("Previous Photo") { session.step(-1) }.keyboardShortcut(.leftArrow, modifiers: .command).disabled(session.photos.isEmpty)
                Divider()
            }
        }
    }
}

@MainActor final class AppDelegate: NSObject, NSApplicationDelegate {
    var session: Session? { didSet { if !waiting.isEmpty { session?.add(waiting); waiting = [] } } }
    /// Files that came before the window did.
    private var waiting: [URL] = []

    /// Photos dropped on the icon in the Dock, or opened with Gossamer.
    func application(_ application: NSApplication, open urls: [URL]) {
        if let session { session.add(urls) } else { waiting += urls }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let session, session.wouldLoseWork else { return .terminateNow }
        return session.confirmLosingWork(action: "Quit") ? .terminateNow : .terminateCancel
    }
}
