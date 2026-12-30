import GossamerCore
import SwiftUI

/// What was dropped, and how to use it, until someone confirms it.
@MainActor @Observable final class ImportDraft
{
    let items: [URL]
    /// Where to read cameras from. If empty, those among `items` count.
    let cameraItems: [URL]
    private(set) var check: ImportCheck?
    private(set) var lineUp = LineUp.checking
    /// What someone chose. Until then, it goes by what works.
    var chosenKind: SplatKind?
    var lens = LensKind.automatic
    /// How many frames to take of each movie, or nil to go by how far the camera moves.
    var frames: Int?
    /// Whether all cameras started together, so that nothing else has to tell when.
    var startedTogether = false
    {
        didSet
        {
            if startedTogether != oldValue
            {
                lineUpMovies()
            }
        }
    }
    /// Whether to use cameras that came along, instead of looking for them
    var usesCameras = true
    private(set) var cameras = Cameras.unknown
    @ObservationIgnored private var work: Task<Void, Never>?

    /// With the choices of `other`, if there is one, and its cameras unless there are new ones
    init(_ items: [URL], cameras: [URL]? = nil, like other: ImportDraft? = nil)
    {
        let cameraItems = cameras ?? other?.cameraItems ?? []
        self.items = items
        self.cameraItems = cameraItems
        if let other
        {
            chosenKind = other.chosenKind
            lens = other.lens
            frames = other.frames
            startedTogether = other.startedTogether
            usesCameras = cameras != nil || other.usesCameras
        }
        work = Task {
            let found = await Task.detached { ImportCheck(items, cameras: cameraItems) }.value
            guard !Task.isCancelled else
            {
                return
            }
            check = found
            if found.isReopened, let use = found.known?.saved?.use
            {
                reopen(use, found.known?.saved?.kind)
            }
            lineUpMovies()
            guard !found.photos.isEmpty, found.movies.isEmpty, found.known != nil else
            {
                return
            }
            fitCameras(await Task.detached { found.photos.compactMap { try? PhotoInfo($0) } }.value)
        }
    }

    /// The same choices as when the cameras were saved
    private func reopen(_ use: SavedCameras.Use, _ kind: String?)
    {
        chosenKind = kind.flatMap(SplatKind.init)
        lens = use.lens.flatMap(LensKind.init) ?? lens
        frames = use.frames ?? frames
        startedTogether = use.clock == MovieSet.Clock.firstFrames.rawValue
    }

    /// Cameras for these photos, or for these movies of one moment, if some came along
    func fit(_ photos: [PhotoInfo], isMoving: Bool) -> Cameras
    {
        guard let known = check?.known else
        {
            return .unknown
        }
        do
        {
            return .fit(try known.fit(photos, isMoving: isMoving))
        }
        catch
        {
            return .failed(error.localizedDescription)
        }
    }

    private func fitCameras(_ photos: [PhotoInfo], isMoving: Bool = false)
    {
        cameras = fit(photos, isMoving: isMoving)
    }

    /// Waits until all is known about the files.
    func settled() async
    {
        var last: Task<Void, Never>?
        while let work, work != last
        {
            last = work
            await work.value
        }
    }

    func stop()
    {
        work?.cancel()
    }

    var kind: SplatKind
    {
        guard obstacle(to: .moving) == nil else
        {
            return .still
        }
        if let chosenKind
        {
            return chosenKind
        }
        if case .failed = lineUp
        {
            return .still
        }
        return .moving
    }

    func obstacle(to kind: SplatKind) -> String?
    {
        check.map { $0.obstacle(to: kind) } ?? "Looking at the files…"
    }

    var canContinue: Bool
    {
        guard obstacle(to: kind) == nil else
        {
            return false
        }
        return kind == .still || lineUp.movies != nil
    }

    private func lineUpMovies()
    {
        guard let check, check.obstacle(to: .moving) == nil else
        {
            return
        }
        work?.cancel()
        lineUp = .checking
        let urls = check.movies.map(\.url)
        let clock: MovieSet.Clock? = startedTogether ? .firstFrames : nil
        work = Task {
            let result = await Task.detached { () -> LineUp in
                do
                {
                    let set = try MovieSet(urls, by: clock)
                    return .done(set, try set.stills(at: 0))
                }
                catch
                {
                    return .failed(error.localizedDescription)
                }
            }.value
            if !Task.isCancelled
            {
                lineUp = result
                if case .done(_, let stills) = result
                {
                    fitCameras(stills, isMoving: true)
                }
            }
        }
    }
}
