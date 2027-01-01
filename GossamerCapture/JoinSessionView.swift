import GossamerCapture
import SwiftUI

struct JoinSessionView: View
{
    @ObservedObject var model: CaptureModel
    let leader: NetworkRigLink.Leader
    @State private var choice: JoinChoice
    @Environment(\.dismiss) private var dismiss

    init(model: CaptureModel, leader: NetworkRigLink.Leader)
    {
        self.model = model
        self.leader = leader
        let trust = model.trustedLeads.first(where: { $0.matches(leader) })
        _choice = State(initialValue: JoinChoice(allowTransfer: trust?.allowsTransfer ?? false, allowCleanup: trust?.allowsCleanup ?? false))
    }

    var body: some View
    {
        NavigationStack {
            Form {
                Section {
                    Text("This iPhone will record when \(leader.name) starts a take.")
                    Toggle("Allow sending takes to the lead’s Mac", isOn: $choice.allowTransfer)
                    Toggle("Let the lead delete Mac-verified takes from this iPhone", isOn: $choice.allowCleanup)
                    if !model.trusts(leader)
                    {
                        Toggle("Remember these choices for this lead", isOn: $choice.remember)
                    }
                } footer: {
                    if choice.remember
                    {
                        Text("This iPhone will join future sessions automatically. Change permissions in Session → Trusted Leads.")
                    }
                    else
                    {
                        Text("Changes apply to this session only. The lead chooses the destination Mac.")
                    }
                }
            }
            .navigationTitle("Join “\(leader.session.name)”?")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Not Now") {
                        model.decline(leader)
                        dismiss()
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Join") {
                        model.join(leader, choice: choice)
                        dismiss()
                    }
                    .disabled(!model.canChangeSession || !model.leaders.contains(leader))
                }
            }
        }
        .interactiveDismissDisabled()
        .presentationDetents([.medium, .large])
    }
}
