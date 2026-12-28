import GossamerCapture
import SwiftUI

/// Who records together, and how.
struct PhonesView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""

    var body: some View
    {
        NavigationStack {
            Form {
                if model.mode == .moving
                {
                    together
                }
                cameras
            }
            .disabled(model.isBusy)
            .navigationTitle(model.mode == .moving ? "Phones" : "Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .onAppear { name = model.name }
        }
    }

    @ViewBuilder private var together: some View
    {
        Section {
            LabeledContent("This iPhone") {
                TextField("Name", text: $name).multilineTextAlignment(.trailing).submitLabel(.done)
                    .onSubmit { if name.isEmpty { name = model.name } else { model.name = name } }
            }
            Picker("Records", selection: Binding(get: { model.part }, set: { model.take(part: $0) })) {
                Text("Alone").tag(CaptureModel.Part.alone)
                Text("Leads").tag(CaptureModel.Part.leading)
                Text("Follows").tag(CaptureModel.Part.following)
            }
            .pickerStyle(.segmented)
        } footer: {
            switch model.part
            {
            case .alone: Text("To film with several iPhones, one leads and up to 7 follow.")
            case .leading: Text("On the other iPhones, choose Follows, then this one. Recording here records on all.")
            case .following: Text("Recording starts and stops with the iPhone you follow.")
            }
        }
        if model.part == .following
        {
            Section("Leading Nearby") {
                if model.leaders.isEmpty
                {
                    HStack {
                        Text("Looking…").foregroundStyle(.secondary)
                        Spacer()
                        ProgressView()
                    }
                }
                ForEach(model.leaders) { leader in
                    Button {
                        model.join(leader)
                    } label: {
                        HStack {
                            Text(leader.name)
                            Spacer()
                            if model.joined == leader
                            {
                                if model.phones.isEmpty
                                {
                                    ProgressView()
                                }
                                else
                                {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                }
                if let error = model.clockError
                {
                    LabeledContent("In step within", value: Self.milliseconds(error))
                }
            }
        }
        if model.part != .alone, !model.phones.isEmpty
        {
            Section("Connected") {
                ForEach(model.phones, id: \.id) { phone in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(phone.status.name)
                            Spacer()
                            Text(phone.status.activity.title).foregroundStyle(phone.status.activity == .failed ? .red : .secondary)
                        }
                        Text(Self.details(phone.status)).font(.caption).foregroundStyle(.secondary)
                        if let note = phone.status.note
                        {
                            Text(note).font(.caption).foregroundStyle(.orange)
                        }
                    }
                }
            }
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
        } header: {
            Text("Cameras")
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

    private static func milliseconds(_ nanoseconds: Int64) -> String
    {
        String(format: "%.1f ms", Double(nanoseconds) / 1e6)
    }

    private static func details(_ status: RigStatus) -> String
    {
        [
            status.clockError.map { $0 == 0 ? "leads" : "in step within \(milliseconds($0))" } ?? "not in step yet",
            status.battery.map { "\(Int($0 * 100))% battery" },
            "\(ByteCountFormatter.string(fromByteCount: status.freeBytes, countStyle: .file)) free",
            status.droppedFrames > 0 ? "\(status.droppedFrames) frames lost" : nil
        ]
        .compactMap { $0 }.joined(separator: " · ")
    }
}
