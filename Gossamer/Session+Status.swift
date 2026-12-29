import Foundation
import GossamerCore

extension Session
{
    var stepTitles: [String]
    {
        movies != nil
            ? MovieStep.allCases.map { $0.title(isKnown: usedKnown) }
            : SplatStep.allCases.map { $0.title(refines: hasRecorded, isKnown: usedKnown) }
    }

    var status: SessionStatus
    {
        if isReading
        {
            return readingStatus
        }
        if isExporting
        {
            return SessionStatus(title: "Exporting", isBusy: true)
        }
        switch phase
        {
        case .choosing: return choosingStatus
        case .working: return workingStatus
        case .finished: return finishedStatus
        case .failed(let message): return SessionStatus(title: "No splat this time", detail: message)
        }
    }

    private var readingStatus: SessionStatus
    {
        guard readProgress > 0 else
        {
            return SessionStatus(title: "Reading files", isBusy: true)
        }
        let share = readProgress.formatted(.percent.precision(.fractionLength(0)))
        return SessionStatus(title: "Picking the sharpest frames", detail: share, fraction: readProgress, isBusy: true)
    }

    private var choosingStatus: SessionStatus
    {
        guard draft == nil else
        {
            return SessionStatus(title: "New splat", detail: "Choose what to make of the files")
        }
        guard !photos.isEmpty else
        {
            return SessionStatus(title: "Gossamer", detail: "Drop photos or movies to begin")
        }
        return SessionStatus(title: "Ready", detail: "\(count(photos.count)) · \(Sidebar.duration(estimate))")
    }

    private var workingStatus: SessionStatus
    {
        guard !isOpening else
        {
            return SessionStatus(title: "Opening splat", isBusy: true)
        }
        let step = min(progress?.step ?? 0, stepTitles.count - 1)
        let title = isRefining ? "Training more" : stepTitles[step]
        let fraction = min(max(progress?.fraction ?? 0, 0), 1)
        guard !isPaused else
        {
            return SessionStatus(title: "Paused", detail: title, fraction: fraction)
        }
        return SessionStatus(title: title, detail: workingDetail, fraction: fraction, isBusy: true)
    }

    private var workingDetail: String
    {
        var parts: [String] = []
        if stage == .training, let last = losses.last
        {
            parts.append("Loss " + last.loss.formatted(.number.precision(.fractionLength(3))))
        }
        if let progress, progress.remaining > 0
        {
            parts.append(Sidebar.duration(progress.remaining) + " left")
        }
        return parts.joined(separator: " · ")
    }

    private var finishedStatus: SessionStatus
    {
        var detail = "\(splatCount.formatted()) splats"
        if let photoMatch
        {
            detail += String(format: " · %.1f dB", photoMatch)
        }
        return SessionStatus(title: "Splat ready", detail: detail)
    }
}
