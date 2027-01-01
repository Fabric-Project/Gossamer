import GossamerCapture
import SwiftUI

/// Another phone of the session in one line, and what is wrong with it if anything is.
struct PhoneRow: View
{
    let status: RigStatus
    /// What it should have focused on
    let aim: Aim?

    var body: some View
    {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            ReadyMark(status: status, aim: aim)
            VStack(alignment: .leading, spacing: 0) {
                Text(status.name).lineLimit(1).truncationMode(.middle)
                if let concern = status.concern
                {
                    Text(concern).font(.caption2).foregroundStyle(status.color).lineLimit(2)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(status.name), \(status.concern ?? (status.isSettling(for: aim) ? "Focusing" : status.activity.title))")
    }
}
