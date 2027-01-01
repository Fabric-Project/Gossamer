import GossamerCapture
import SwiftUI

struct FollowerCleanupSection: View
{
    @ObservedObject var model: CaptureModel
    @State private var selection: [String: CleanupOffer] = [:]
    @State private var confirming = false

    var body: some View
    {
        let eligible = model.phones.filter { phone in
            guard let offer = phone.status.cleanupOffer else { return false }
            return offer.shoot == model.activeShoot
        }
        Section {
            ForEach(model.phones, id: \.id) { phone in
                LabeledContent(phone.status.name) {
                    if phone.status.isCleaning == true { ProgressView() }
                    else if let result = phone.status.cleanupResult { Text(result) }
                    else if let offer = phone.status.cleanupOffer { Text("\(offer.count) verified") }
                    else { Text("Skipped").foregroundStyle(.secondary) }
                }
            }
            Button("Clear Verified Takes on Followers", role: .destructive) {
                selection = Dictionary(uniqueKeysWithValues: eligible.compactMap { phone in
                    phone.status.cleanupOffer.map { (phone.id, $0) }
                })
                confirming = true
            }
            .disabled(eligible.isEmpty || !model.canChangeSession)
        } header: {
            Text("Follower Storage · \(eligible.count) of \(model.phones.count) eligible")
        } footer: {
            Text("Only connected phones that allow cleanup and have verified every remaining take in this session are eligible.")
        }
        .confirmationDialog("Delete \(selection.values.reduce(0) { $0 + $1.count }) recordings from \(selection.count) followers?",
            isPresented: $confirming, titleVisibility: .visible) {
            Button("Delete from Followers", role: .destructive) { model.clearFollowers(selection) }
        } message: {
            Text("Check that the Mac copies still exist. This permanently removes the selected followers’ copies of “\(model.session?.name ?? "")”. This iPhone and other sessions are unaffected.")
        }
    }
}
