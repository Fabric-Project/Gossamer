import SwiftUI

/// Says on a picture what it is and what became of it, so that this takes no room next to it.
struct PictureCaption: View
{
    let title: String
    let status: PhotoStatus

    var body: some View
    {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).lineLimit(1).truncationMode(.middle).monospacedDigit()
            if let symbol = status.symbol
            {
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Image(systemName: symbol).foregroundStyle(status.color)
                    Text(status.title).multilineTextAlignment(.leading)
                }
            }
        }
        .font(.caption.weight(.medium)).foregroundStyle(.white)
        .padding(.horizontal, 6).padding(.vertical, 4)
        .background(.black.opacity(0.6), in: .rect(cornerRadius: 6))
        .padding(4)
    }
}
