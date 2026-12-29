import GossamerCore

extension Session
{
    var stage: Stage
    {
        switch phase
        {
        case .choosing: .media
        case .finished: .splat
        case .working: isOpening ? .splat : workingStage
        case .failed: progress == nil && wasOpened ? .splat : workingStage
        }
    }

    /// By the step it was at last, which is also where it failed
    private var workingStage: Stage
    {
        guard !isRefining else
        {
            return .training
        }
        let step = progress?.step ?? 0
        let isPlacing = movies != nil ? step == MovieStep.findingCameras.rawValue : step < SplatStep.training.rawValue
        return isPlacing ? .cameras : .training
    }

    func mark(of other: Stage) -> StageMark
    {
        guard other == stage else
        {
            return other.rawValue < stage.rawValue ? .done : .waiting
        }
        switch phase
        {
        case .failed: return .failed
        case .finished: return .done
        case .choosing, .working: return .current
        }
    }

    /// Back to the photos and settings, from wherever it is
    func returnToMedia()
    {
        if isWorking
        {
            askToCancel()
        }
        else
        {
            changeSettings()
        }
    }
}
