import GossamerCapture
import GossamerCore
import SwiftUI

/// How large the pictures of each camera are, and what the iPhone made of that wish.
struct ResolutionSection: View
{
    @ObservedObject var model: CaptureModel
    let cameras: CameraRig.Description

    private static let keys: [WritableKeyPath<RigSettings, PictureSize?>] = [\.size, \.secondSize]

    var body: some View
    {
        Section {
            ForEach(Array(zip(cameras.lenses, Self.keys).enumerated()), id: \.offset) { i, camera in
                picker(camera.0.name.title, camera.1, cameras.offered.indices.contains(i) ? cameras.offered[i] : [])
            }
        } header: {
            Text("Resolution")
        } footer: {
            Text(notes.joined(separator: " "))
        }
        .disabled(model.part == .following)
    }

    private func picker(_ title: String, _ key: WritableKeyPath<RigSettings, PictureSize?>, _ offered: [PictureSize]) -> some View
    {
        Picker(title, selection: model.setting(key)) {
            Text("Automatic").tag(PictureSize?.none)
            ForEach(choices(offered, model.settings[keyPath: key]), id: \.self) { Text(Self.name($0)).tag(Optional($0)) }
        }
    }

    /// What was chosen stays in the list, even if the cameras in use now don't have it.
    private func choices(_ offered: [PictureSize], _ chosen: PictureSize?) -> [PictureSize]
    {
        let large = offered.filter { $0.width >= 1280 }
        return if let chosen, !large.contains(chosen) { [chosen] + large } else { large }
    }

    private static func name(_ size: PictureSize) -> String
    {
        "\(String(size.width)) × \(String(size.height))"
    }

    // MARK: Below

    private var recorded: [PictureSize] { cameras.lenses.map { PictureSize($0.width, $0.height) } }

    private var isReduced: Bool
    {
        zip(Self.keys, recorded).contains { key, size in model.settings[keyPath: key].map { $0 != size } ?? false }
    }

    private var notes: [String]
    {
        guard model.activity != .starting else
        {
            return ["Changing the cameras…"]
        }
        let sizes = recorded.map(Self.name).joined(separator: " and ")
        return [
            isReduced ? "This iPhone can't do that with these cameras. It records \(sizes)." : "Records \(sizes).",
            cameras.pressureCost > 1 ? "It may get hot and stop during long takes." : nil,
            cameras.lenses.count > 1 ? "Without a second camera, larger sizes may be possible." : nil,
            model.part == .leading ? "Other iPhones use the nearest size they have." : nil
        ].compactMap { $0 }
    }
}
