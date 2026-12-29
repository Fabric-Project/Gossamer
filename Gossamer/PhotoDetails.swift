import GossamerCore
import SwiftUI
import simd

/// What the file says about the photo.
struct PhotoDetails: View
{
    let photo: PhotoInfo
    @State private var details: [PhotoDetail] = []

    var body: some View
    {
        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 8, verticalSpacing: 3) {
            ForEach(details) { detail in
                GridRow {
                    Text(detail.name).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                    Text(detail.value).textSelection(.enabled).fixedSize(horizontal: false, vertical: true).frame(
                        maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .font(.caption)
        .task { details = await photo.details() }
    }
}
