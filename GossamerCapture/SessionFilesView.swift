import SwiftUI

/// A collapsed shoot keeps large Camera Rolls easy to scan.
struct SessionFilesView<Row: View>: View
{
    @ObservedObject var model: CaptureModel
    let group: CaptureModel.SessionGroup
    let row: (CaptureModel.Saved) -> Row
    @State private var confirmDelete = false

    var body: some View
    {
        DisclosureGroup {
            ForEach(group.files, content: row)
            if model.part != .following, model.seesPairedMac, group.id != model.activeShoot
            {
                Button("Send This iPhone’s Takes to Mac") { model.sendLocal(group.id) }
                    .disabled(!model.canChangeSession)
            }
            if group.verified
            {
                Button("Delete Verified Takes from iPhone", role: .destructive) { confirmDelete = true }
                    .disabled(!model.canChangeSession)
            }
            else
            {
                Text("Send all takes to a Mac to enable cleanup.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        } label: {
            VStack(alignment: .leading) {
                Text(group.session.name)
                Text("\(group.session.created, format: .dateTime.month().day().hour().minute()) · \(group.files.count) takes · \(group.bytes, format: .byteCount(style: .file))")
                    .font(.caption).foregroundStyle(.secondary)
                if group.verified { Label("Verified by Mac", systemImage: "checkmark.circle").font(.caption) }
            }
        }
        .confirmationDialog("Delete \(group.files.count) takes from “\(group.session.name)”?", isPresented: $confirmDelete,
            titleVisibility: .visible) {
            Button("Delete Local Takes", role: .destructive) {
                let selection = group
                Task { await model.deleteVerifiedTakes(selection) }
            }
        } message: {
            Text("This removes only this iPhone’s recordings. Check that you still have the Mac copy. Splats and other phones are unaffected.")
        }
    }
}
