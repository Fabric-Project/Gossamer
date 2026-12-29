import GossamerCapture
import SwiftUI

/// Asks to join a session that a phone nearby leads.
struct JoinAlert: ViewModifier
{
    @ObservedObject var model: CaptureModel
    /// Whether nothing covers the view, for an alert can't show below a sheet.
    let isClear: Bool

    func body(content: Content) -> some View
    {
        let leader = isClear ? model.invitation : nil
        content.alert(
            "Join “\(leader?.session.name ?? "")” on \(leader?.name ?? "")?",
            isPresented: Binding(get: { leader != nil }, set: { _ in }), presenting: leader
        ) { leader in
            Button("Join") { model.join(leader) }
            Button("Not Now", role: .cancel) { model.decline(leader) }
        } message: { leader in
            Text("This iPhone then records whenever \(leader.name) does.")
        }
    }
}
