import GossamerCapture
import SwiftUI

/// Who records together.
struct SessionView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var session = ""

    var body: some View
    {
        NavigationStack {
            Form {
                together
            }
            .disabled(model.isBusy)
            .navigationTitle("Session")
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
        if model.part == .following
        {
            Section("Send Shoot to Mac") {
                Toggle("Let the lead send my takes", isOn: $model.allowsTransfer)
                    .disabled(model.sending)
                Text("Only allow a trusted lead to choose where your original recordings go.")
                if let status = model.transferStatus { Text(status) }
                if model.sending { Button("Cancel My Transfer", role: .destructive, action: model.cancelTransfer) }
            }
        }
        if model.part != .alone, !model.phones.isEmpty
        {
            Section("Connected") {
                ForEach(model.phones, id: \.id) { phone in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            ReadyMark(status: phone.status, aim: model.aim)
                            Text(phone.status.name)
                            Spacer()
                            Text(phone.status.isSettling(for: model.aim) ? "Focusing" : phone.status.activity.title).foregroundStyle(phone.status.activity == .failed ? .red : .secondary)
                        }
                        Text(Self.details(phone.status)).font(.caption).foregroundStyle(.secondary)
                        if let transfer = phone.status.transfer { Text(transfer).font(.caption) }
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
