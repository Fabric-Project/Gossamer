import AppKit
import KataCore
import SwiftUI
import UniformTypeIdentifiers

/// How large the photos are that a splat learns from.
enum TrainingSize: String, CaseIterable, Identifiable {
    case fast = "Fast", balanced = "Balanced", full = "Full"

    var id: Self { self }
    var longestSide: Int? { switch self { case .fast: 1000; case .balanced: 1600; case .full: nil } }
    var note: String {
        switch self {
        case .fast: "Photos at up to 1000 pixels. Quickest."
        case .balanced: "Photos at up to 1600 pixels. Sharper."
        case .full: "Photos at their original size. Slowest, and needs the most memory."
        }
    }
}

/// One splat from photos to export: what the window shows.
@MainActor @Observable final class Session {
    enum Phase { case choosing, working, finished, failed(String) }

    private(set) var phase = Phase.choosing
    private(set) var photos: [PhotoInfo] = []
    private(set) var unreadable: [String] = []
    private(set) var isReading = false
    var size = TrainingSize.balanced
    private(set) var progress: SplatProgress?
    private(set) var splatCount = 0
    private(set) var leftOut: [String] = []
    /// True once there is something to look at.
    private(set) var hasPreview = false
    private(set) var isSaved = false
    private(set) var isExporting = false
    var exportError: String?

    let viewport = Viewport()
    @ObservationIgnored private var engine: SplatEngine?

    var isWorking: Bool { if case .working = phase { true } else { false } }
    var isFinished: Bool { if case .finished = phase { true } else { false } }
    var wouldLoseWork: Bool { isWorking || isFinished && !isSaved }

    var settings: SplatSettings {
        var settings = SplatSettings()
        settings.longestSide = size.longestSide
        return settings
    }

    func estimate(_ size: TrainingSize) -> Double {
        var settings = SplatSettings()
        settings.longestSide = size.longestSide
        return SplatJob.estimate(photos: photos, settings: settings)
    }

    // MARK: Photos

    func choosePhotos() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.image, .folder]
        panel.message = "Choose photos, or a folder of photos."
        if panel.runModal() == .OK { add(panel.urls) }
    }

    /// Adds to the photos chosen so far, or starts over if a splat was already made.
    func add(_ urls: [URL]) {
        guard !isWorking, !isReading, !urls.isEmpty else { return }
        if case .choosing = phase {} else {
            if wouldLoseWork && !confirmLosingWork(action: "Start Over") { return }
            reset()
        }
        isReading = true
        let known = photos.map(\.url)
        Task {
            let found = await Task.detached { PhotoInfo.collect(known + urls) }.value
            (photos, isReading) = (found.photos, false)
            unreadable = Array(Set(unreadable + found.unreadable)).sorted()
        }
    }

    func startOver() {
        if wouldLoseWork && !confirmLosingWork(action: "Start Over") { return }
        reset()
    }

    private func reset() {
        engine?.stop()
        engine = nil
        viewport.clear()
        (phase, photos, unreadable, progress, leftOut) = (.choosing, [], [], nil, [])
        (hasPreview, isSaved, splatCount) = (false, false, 0)
    }

    // MARK: Making the splat

    func start() {
        guard photos.count >= 3, !isWorking else { return }
        (phase, progress, leftOut, hasPreview, isSaved) = (.working, nil, [], false, false)
        viewport.clear()
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        let names = photos.map(\.url.lastPathComponent)
        engine.start(photos, settings) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else { return }
                switch event {
                case .progress(let progress): self.progress = progress
                case .placed(let unplaced): self.leftOut = unplaced.map { names[$0] }
                case .training(let count): (self.splatCount, self.hasPreview) = (count, true)
                case .finished(let count): (self.splatCount, self.phase) = (count, .finished)
                case .failed(let message): self.phase = .failed(message)
                case .stopped: break
                }
            }
        }
    }

    /// Keeps the photos, so that another training size can be tried.
    func cancel() {
        engine?.stop()
        engine = nil
        viewport.clear()
        (phase, progress, hasPreview) = (.choosing, nil, false)
    }

    /// Back to the photos and settings.
    func changeSettings() {
        if isFinished && !isSaved && !confirmLosingWork(action: "Go Back") { return }
        cancel()
    }

    func export() {
        guard isFinished, !isExporting, let engine else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "ply") ?? .data]
        let folder = photos.first?.url.deletingLastPathComponent().lastPathComponent ?? "Splat"
        panel.nameFieldStringValue = "\(folder).ply"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        isExporting = true
        engine.export(to: url) { [weak self] error in
            Task { @MainActor in
                guard let self else { return }
                self.isExporting = false
                if let error { self.exportError = error } else if self.engine === engine { self.isSaved = true }
            }
        }
    }

    func confirmLosingWork(action: String) -> Bool {
        let alert = NSAlert()
        alert.messageText = isWorking ? "Stop making this splat?" : "Discard this splat?"
        alert.informativeText = isWorking ? "What is done so far will be lost." : "It has not been exported yet."
        alert.addButton(withTitle: action)
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }
}
