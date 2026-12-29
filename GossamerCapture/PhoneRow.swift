import GossamerCapture
import SwiftUI

/// Another phone of the session in one line, and what is wrong with it if anything is.
struct PhoneRow: View
{
    let status: RigStatus

    var body: some View
    {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Image(systemName: status.activity == .recording ? "record.circle" : "circle.fill").font(.system(size: 8))
                .foregroundStyle(status.color)
            VStack(alignment: .leading, spacing: 0) {
                Text(status.name).lineLimit(1).truncationMode(.middle)
                if let concern = status.concern
                {
                    Text(concern).font(.caption2).foregroundStyle(status.color).lineLimit(2)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(status.name), \(status.concern ?? status.activity.title)")
    }
}
