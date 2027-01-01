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
        content.sheet(item: Binding(get: { leader }, set: { _ in })) { invitation in
            JoinSessionView(model: model, leader: invitation)
                .id(invitation.session.id)
        }
    }
}
