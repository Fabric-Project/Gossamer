import GossamerCapture
import SwiftUI

/// Who records together.
struct SessionView: View
{
    @ObservedObject var model: CaptureModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var session = ""
    @State private var nextName = ""
    @State private var creating = false
    @State private var selected: NetworkRigLink.Leader?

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
            .sheet(item: $selected) { JoinSessionView(model: model, leader: $0) }
            .alert("New Session", isPresented: $creating) {
                TextField("Session name", text: $nextName)
                Button("Cancel", role: .cancel) {}
                Button("Start") {
                    useName()
                    useSession()
                    model.lead(SessionName.from(nextName))
                    session = model.session?.name ?? session
                }
            } message: {
                Text("Keep the current camera settings and start at Take 1. Earlier recordings stay in Camera Roll.")
            }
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
        if model.part != .following, !model.resumable.isEmpty
        {
            Section {
                DisclosureGroup("Resume Session") {
                    ForEach(model.resumable) { saved in
                        Button {
                            useName()
                            useSession()
                            model.resume(saved)
                            session = model.session?.name ?? session
                        } label: {
                            VStack(alignment: .leading) {
                                Text(saved.name)
                                Text("\(saved.created, format: .dateTime.month().day().hour().minute()) · Next take \(saved.nextTake.number)")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            }
            .disabled(!model.canChangeSession)
        }
        if model.part == .following
        {
            if let lead = model.joined, !model.trusts(lead)
            {
                Section {
                    Button("Trust \(lead.name) and Auto-Join", action: model.trustJoinedLead)
                        .disabled(!model.phones.contains { $0.id == lead.id })
                } footer: {
                    Text("This lead can start recording on this iPhone in future sessions. You can separately allow sending in future sessions below.")
                }
            }
            Section("Send Shoot to Mac") {
                Toggle("Let the lead send my takes", isOn: $model.allowsTransfer)
                    .disabled(model.sending)
                Toggle("Let the lead delete verified takes", isOn: $model.allowsCleanup)
                Text("For this session only. Deletion lets the lead clear this iPhone’s takes after Mac verification without another prompt.")
                if let result = model.cleanupResult { Text(result) }
                if let status = model.transferStatus { Text(status) }
                if model.sending { Button("Cancel My Transfer", role: .destructive, action: model.cancelTransfer) }
            }
        }
        if !model.trustedLeads.isEmpty
        {
            Section {
                ForEach(model.trustedLeads) { lead in
                    LabeledContent(lead.name) {
                        Button("Forget", role: .destructive) { model.forgetLead(lead) }
                    }
                    Toggle("Allow sending in future sessions", isOn: Binding(
                        get: { lead.allowsTransfer },
                        set: { model.setTransferPermission($0, for: lead) }
                    ))
                    .accessibilityLabel("Allow \(lead.name) to send takes in future sessions")
                    Toggle("Allow deleting verified takes in future sessions", isOn: Binding(
                        get: { lead.allowsCleanup },
                        set: { model.setCleanupPermission($0, for: lead) }
                    ))
                    .accessibilityLabel("Allow \(lead.name) to delete verified takes in future sessions")
                }
            } header: {
                Text("Trusted Leads")
            } footer: {
                Text("Trusted leads can start recording automatically. Sending and deletion permissions apply now and on future joins. Deletion needs no further prompt on this phone. Forget clears all saved permissions.")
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
            .disabled(!model.canChangeSession)
        } header: {
            Text("Lead a Session")
        } footer: {
            Text("Up to 31 other iPhones can join. Phones that trust this lead join automatically when Capture is ready.")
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
                    selected = leader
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
            Button("New Session") {
                nextName = ""
                creating = true
            }
            .disabled(!model.canChangeSession)
            Button("End Session", role: .destructive) { model.leaveSession() }
                .disabled(!model.canChangeSession)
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
                .disabled(model.checkingFiles)
            Text("Stay independent for this session, even after reopening Capture. You can still rejoin from Sessions Nearby.")
                .font(.caption).foregroundStyle(.secondary)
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
