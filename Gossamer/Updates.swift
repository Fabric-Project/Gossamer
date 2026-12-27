import Sparkle
import SwiftUI

/// The menu item that looks for a newer Gossamer. Sparkle also looks once a day by itself.
struct CheckForUpdates: View {
    @MainActor private final class Model: ObservableObject {
        @Published var canCheck = false
        init(_ updater: SPUUpdater) { updater.publisher(for: \.canCheckForUpdates).assign(to: &$canCheck) }
    }

    private let updater: SPUUpdater
    @StateObject private var model: Model

    init(_ updater: SPUUpdater) {
        self.updater = updater
        _model = StateObject(wrappedValue: Model(updater))
    }

    var body: some View { Button("Check for Updates…") { updater.checkForUpdates() }.disabled(!model.canCheck) }
}
