import SwiftUI

@main
struct GossamerApp: App
{
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate
    @State private var session = Session()

    var body: some Scene
    {
        Window("Gossamer", id: "main") {
            ContentView(session: session)
                .onAppear { delegate.session = session }
        }
        .defaultSize(width: 1240, height: 860)
        .windowToolbarStyle(.unified(showsTitle: false))
        .commands {
            CommandGroup(replacing: .appInfo) { AboutButton() }
            CommandGroup(replacing: .help) { Link("Gossamer on GitHub", destination: About.repository) }
            CommandGroup(replacing: .newItem) {
                ReceiveShootButton()
                Button("New Splat") { session.startOver() }.keyboardShortcut("n").disabled(session.isExporting)
                Button("Open…") { session.choosePhotos() }.keyboardShortcut("o").disabled(session.isWorking)
                Button("Add COLMAP Cameras…") { session.chooseCameras() }.disabled(!session.canAddCameras)
                Button(session.project == nil ? "Save Project…" : "Save Project") { session.saveProject() }.keyboardShortcut("s").disabled(
                    !session.canSaveCameras)
                Button("Save Cameras…") { session.saveCameras() }.disabled(!session.canSaveCameras)
                Button("Export Splat…") { session.export() }.keyboardShortcut("e").disabled(!session.isFinished || session.draft != nil)
            }
            SidebarCommands()
            InspectorCommands()
            CommandMenu("Splat") {
                RunButton(session: session).keyboardShortcut("r")
                CancelButton(session: session).keyboardShortcut(".")
                Divider()
                Button("Train More") { session.trainMore() }.keyboardShortcut("t").disabled(!session.canTrainMore)
            }
            CommandGroup(before: .toolbar) {
                Toggle("Show Cameras", isOn: $session.showsCameras).keyboardShortcut("k").disabled(!session.hasCameras)
                Button(session.isPlaying ? "Pause" : "Play") { session.isPlaying.toggle() }.keyboardShortcut(.space, modifiers: [])
                    .disabled(!session.hasClip)
                Button("Show Everything") { session.viewport.overview() }.keyboardShortcut("0").disabled(!session.hasCameras)
                Button("Next Photo") { session.step(1) }.keyboardShortcut(.rightArrow, modifiers: .command).disabled(session.photos.isEmpty)
                Button("Previous Photo") { session.step(-1) }.keyboardShortcut(.leftArrow, modifiers: .command).disabled(
                    session.photos.isEmpty)
                Divider()
            }
        }

        Window("Receive Shoot", id: "receive-shoot") { ReceiveShootView() }
            .defaultSize(width: 520, height: 400).restorationBehavior(.disabled).commandsRemoved()

        Window("About Gossamer", id: About.id) { About() }.windowResizability(.contentSize).defaultPosition(.center).restorationBehavior(
            .disabled
        ).commandsRemoved()
    }
}
