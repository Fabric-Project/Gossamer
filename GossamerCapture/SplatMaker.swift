import Foundation
import GossamerCore
import Observation
import os
import UIKit

/// What a splat is made with: the same settings as in Gossamer on a Mac, as far as a phone has the memory and the time.
struct SplatOptions: Equatable {
    enum Preset: String, CaseIterable { case fast = "Fast", balanced = "Balanced", full = "Full" }

    var frames = 80, longestSide = 960, retries = 1, degree = 3
    var matches = MatchCount.fast
    var stepsPerPhoto = TrainingOptions.usualStepsPerPhoto, density = 0.5
    var usesLidar = true, holdsOut = false

    static let allFrames = [40, 80, 120], allSides = [640, 960, 1280]

    /// The preset that the settings it is about are those of, or nil if none
    var preset: Preset? {
        get { Preset.allCases.first { Self.values($0) == (longestSide, matches, retries, stepsPerPhoto) } }
        set { if let newValue { (longestSide, matches, retries, stepsPerPhoto) = Self.values(newValue) } }
    }

    private static func values(_ preset: Preset) -> (Int, MatchCount, Int, Double) {
        switch preset {
        case .fast: (640, .fast, 0, TrainingOptions.usualStepsPerPhoto)
        case .balanced: (960, .fast, 1, TrainingOptions.usualStepsPerPhoto)
        case .full: (1280, .high, 2, 3 * TrainingOptions.usualStepsPerPhoto)
        }
    }

    func steps(photos: Int) -> Int { TrainingOptions.steps(photos: photos, perPhoto: stepsPerPhoto) }

    func settings(photos: Int) -> SplatSettings {
        var settings = SplatSettings.phone
        (settings.longestSide, settings.matches, settings.retries, settings.usesLidar, settings.holdsOut) = (longestSide, matches, retries, usesLidar, holdsOut)
        (settings.training.density, settings.training.degree, settings.training.steps) = (density, degree, steps(photos: photos))
        return settings
    }
}

/// Makes a splat of a take, on this phone.
@MainActor @Observable final class SplatMaker {
    enum Step: Equatable { case picking(Double), choosing, working(String, Double, remaining: Double), done(splats: Int, match: Double, heldMatch: Double?), failed(String) }

    private(set) var step = Step.picking(0) {
        didSet {
            #if DEBUG
            let name = switch step { case .working(let title, let share, _): "\(title) \(Int(share * 10) * 10)%"; case .picking(let share): "picking \(Int(share * 10) * 10)%"; default: "\(step)" }
            if name != told { told = name; print("[splat] \(name), \(Self.memory)") }
            #endif
        }
    }
    private(set) var exported: URL?
    @ObservationIgnored let viewport = Viewport()
    @ObservationIgnored private var engine: SplatEngine?
    @ObservationIgnored private var picking: Task<Void, Never>?
    /// What to pick again when the app is back in front
    @ObservationIgnored private var interrupted: (movie: URL, frames: Int)?
    @ObservationIgnored private var picked: (movie: URL, frames: Int)?

    #if DEBUG
    @ObservationIgnored private var told = ""

    /// What the app uses, as the system counts it when it decides whether to end it, and what is left until then
    private static var memory: String {
        var info = task_vm_info_data_t(), count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        _ = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) } }
        return String(format: "%.2f GB used, %.2f GB at most so far, %.2f GB left", Double(info.phys_footprint) / 1e9, Double(info.ledger_phys_footprint_peak) / 1e9, Double(os_proc_available_memory()) / 1e9)
    }
    #endif

    /// The frames of the movie that the splat learns from, and what became of each
    private(set) var photos: [PhotoInfo] = []
    private(set) var statuses: [PhotoStatus] = []
    private(set) var selection: Int?
    /// How far the splat was from its frames while it learned, by share of the training done
    private(set) var losses: [(share: Double, loss: Double)] = []
    private(set) var splatCount = 0
    /// Whether the 3D view shows what the phone recorded, until the splat's own cameras are known
    private(set) var isRecorded = false
    @ObservationIgnored private var recording: Task<Void, Never>?
    var showsCameras = true { didSet { viewport.showCameras(showsCameras) } }

    var problems: [Int] { statuses.indices.filter { statuses[$0].needsAttention } }
    func status(_ photo: Int) -> PhotoStatus { statuses.indices.contains(photo) ? statuses[photo] : .waiting }
    var isWorking: Bool { if case .working = step { true } else { false } }

    /// Selects a frame, and looks through its camera if it has one.
    func select(_ photo: Int?) {
        selection = photo
        viewport.visit(photo)
    }

    /// Looks for the sharpest frames.
    func pick(_ movie: URL, frames: Int) {
        guard engine == nil else { return }
        picking?.cancel()
        picked = (movie, frames)
        UIApplication.shared.isIdleTimerDisabled = true
        (step, photos, statuses, selection) = (.picking(0), [], [], nil)
        picking = Task {
            let work = Task.detached(priority: .userInitiated) {
                try PhotoInfo.collect([movie], frames: frames) { share in
                    try Task.checkCancellation()
                    Task { @MainActor [weak self] in if case .picking(let known) = self?.step, share > known { self?.step = .picking(share) } }
                }.photos
            }
            let found = await withTaskCancellationHandler { try? await work.value } onCancel: { work.cancel() }
            guard !Task.isCancelled else { return }
            photos = found ?? []
            finish(photos.isEmpty ? .failed("This movie can't be read.") : .choosing)
            showRecorded()
        }
    }

    private func showRecorded() {
        recording?.cancel()
        isRecorded = false
        viewport.clear()
        viewport.showCameras(showsCameras)
        let photos = photos
        recording = Task {
            let scene = await Task.detached { PreviewScene(recorded: photos) }.value
            guard !Task.isCancelled, step == .choosing, let scene else { return }
            viewport.showRecorded(scene)
            isRecorded = true
        }
    }

    func make(_ movie: URL, _ options: SplatOptions) {
        guard engine == nil, step == .choosing else { return }
        UIApplication.shared.isIdleTimerDisabled = true
        recording?.cancel()
        let refines = isRecorded
        step = .working(refines ? "Refining cameras" : "Finding cameras", 0, remaining: 0)
        let engine = SplatEngine(viewport: viewport)
        self.engine = engine
        engine.start(.photos(photos, options.settings(photos: photos.count))) { [weak self] event in
            Task { @MainActor in
                guard let self, self.engine === engine else { return }
                switch event {
                case .progress(let p):
                    let title = switch SplatStep(rawValue: p.step) { case .findingCameras: refines ? "Reading cameras" : "Finding cameras"; case .placingPhotos: refines ? "Refining cameras" : "Placing frames"; default: "Training" }
                    self.step = .working(title, p.fraction, remaining: p.remaining)
                case .locating(let known): self.statuses = self.photos.indices.map { known.contains($0) ? .used : .waiting }
                case .placed(let found, let held):
                    self.statuses = found.statuses(of: self.photos.count, held: held)
                    self.viewport.mark(Set(found.shots.filter { found.doubt($0) != nil }.map(\.photo)))
                case .training(let count, let loss, let share):
                    self.splatCount = count
                    self.losses.append((share, loss))
                case .finished(let splats, let match, let heldMatch, _):
                    self.finish(.done(splats: splats, match: match, heldMatch: heldMatch))
                    self.export(movie)
                case .failed(let reason): self.finish(.failed(reason))
                default: break
                }
            }
        }
    }

    /// Keeps the frames, so that other settings can be tried.
    func changeSettings() {
        engine?.stop()
        engine = nil
        UIApplication.shared.isIdleTimerDisabled = false
        viewport.clear(keepsRecorded: true)
        viewport.showCameras(showsCameras)
        (statuses, selection, exported, losses, splatCount) = ([], nil, nil, [], 0)
        step = photos.isEmpty ? .failed("This movie can't be read.") : .choosing
        if step == .choosing, !isRecorded { showRecorded() }
    }

    private func finish(_ step: Step) {
        self.step = step
        UIApplication.shared.isIdleTimerDisabled = false
    }

    /// Next to the movie, so that it can be shared and is not lost
    private func export(_ movie: URL) {
        let url = movie.deletingPathExtension().appendingPathExtension("ply")
        engine?.export(to: url, picture: CaptureModel.picture(of: url)) { [weak self] error in Task { @MainActor in if error == nil { self?.exported = url } } }
    }

    /// Holds the work while the app isn't in front, as iOS allows no work on the GPU then. Picking frames is short, and starts over.
    func pause(_ pauses: Bool) {
        engine?.pause(pauses)
        if pauses, case .picking = step {
            picking?.cancel()
            interrupted = picked
        } else if !pauses, let again = interrupted {
            interrupted = nil
            pick(again.movie, frames: again.frames)
        }
    }

    func stop() {
        picking?.cancel()
        recording?.cancel()
        engine?.stop()
        engine = nil
        UIApplication.shared.isIdleTimerDisabled = false
    }
}
