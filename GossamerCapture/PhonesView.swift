import GossamerCapture
import SwiftUI

/// Who records together, and how.
struct PhonesView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var session = ""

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
            .onAppear {
                name = model.name
                session = model.session?.name ?? SessionName.suggestion
            }
            .onDisappear {
                useName()
                useSession()
            }
        }
    }

    @ViewBuilder private var together: some View
    {
        Section {
            LabeledContent("This iPhone") {
                TextField("Name", text: $name).multilineTextAlignment(.trailing).textInputAutocapitalization(.never)
                    .autocorrectionDisabled().submitLabel(.done).onSubmit(useName)
            }
        } footer: {
            Text("Other iPhones see this name, and movies of a session are named after it.")
        }
        switch model.part
        {
        case .alone:
            newSession
            nearby
        case .leading: ownSession
        case .following: joinedSession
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

    private var newSession: some View
    {
        Section {
            TextField("Name", text: $session).autocorrectionDisabled().submitLabel(.done)
            Button("Start Session") {
                useName()
                session = SessionName.from(session)
                model.lead(session)
            }
        } header: {
            Text("Lead a Session")
        } footer: {
            Text("Up to 7 iPhones nearby can join. Each one with Gossamer Capture open is asked. Recording here then records on all.")
        }
    }

    private var nearby: some View
    {
        Section("Sessions Nearby") {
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
                    useName()
                    model.join(leader)
                } label: {
                    LabeledContent(leader.session.name, value: leader.name)
                }
            }
        }
    }

    private var ownSession: some View
    {
        Section("You Lead") {
            LabeledContent("Session") {
                TextField("Name", text: $session).autocorrectionDisabled().multilineTextAlignment(.trailing).submitLabel(.done).onSubmit(
                    useSession)
            }
            LabeledContent("Next", value: "Take \(model.nextTake?.number ?? 1)")
            Button("End Session", role: .destructive) { model.leaveSession() }
        }
    }

    private var joinedSession: some View
    {
        Section("You Follow") {
            LabeledContent("Session", value: model.joined?.session.name ?? "")
            LabeledContent("Led by", value: model.joined?.name ?? "")
            if model.phones.isEmpty
            {
                LabeledContent("Connecting…") { ProgressView() }
            }
            else if let error = model.clockError
            {
                LabeledContent("In step within", value: Self.milliseconds(error))
            }
            Button("Leave Session", role: .destructive) { model.leaveSession() }
        }
    }

    private func useName()
    {
        let typed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        name = typed.isEmpty ? model.name : typed
        if name != model.name
        {
            model.name = name
        }
    }

    private func useSession()
    {
        guard model.part == .leading else
        {
            return
        }
        session = SessionName.from(session)
        model.renameSession(session)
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
