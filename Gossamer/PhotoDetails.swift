import Charts
import GossamerCore
import SwiftUI
import simd

/// What the file says about the photo, on demand.
struct PhotoDetails: View
{
    let photo: PhotoInfo
    @AppStorage("showsPhotoDetails") private var isShown = false
    @State private var details: [PhotoDetail] = []

    var body: some View
    {
        DisclosureGroup("Info", isExpanded: $isShown) {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 8, verticalSpacing: 3) {
                ForEach(details) { detail in
                    GridRow {
                        Text(detail.name).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                        Text(detail.value).textSelection(.enabled).fixedSize(horizontal: false, vertical: true).frame(
                            maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .padding(.top, 4)
        }
        .font(.caption)
        .task { details = await photo.details() }
    }
}
