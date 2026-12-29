import GossamerCapture
import SwiftUI

/// What the cameras record. In a session, the phone that leads decides for all.
struct CameraSettingsView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.dismiss) private var dismiss

    var body: some View
    {
        NavigationStack {
            Form { cameras }
                .disabled(model.isBusy)
                .navigationTitle("Camera")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }

    private var cameras: some View
    {
        Section {
            Picker("Second camera", selection: setting(\.second)) {
                Text("Ultra wide").tag(RigSettings.Second.ultraWide)
                Text("Telephoto").tag(RigSettings.Second.telephoto)
                Text("None").tag(RigSettings.Second.none)
            }
            Picker("Frames per second", selection: setting(\.frameRate)) { ForEach([24, 30, 60], id: \.self) { Text("\($0)").tag($0) } }
            Picker("Longest exposure", selection: setting(\.shutter)) {
                ForEach([24, 30, 60, 120, 250, 500], id: \.self) { Text("1/\($0) s").tag($0) }
            }
        } footer: {
            Text(
                model.part == .following
                    ? "The iPhone you follow decides."
                    : "Shorter exposures blur less, but need more light. None is longer than a frame: 1/24 s takes 24 frames per second.")
        }
        .disabled(model.part == .following)
    }

    private func setting<T>(_ key: WritableKeyPath<RigSettings, T>) -> Binding<T>
    {
        Binding(
            get: { model.settings[keyPath: key] },
            set: {
                var new = model.settings
                new[keyPath: key] = $0
                model.change(new)
            })
    }
}
