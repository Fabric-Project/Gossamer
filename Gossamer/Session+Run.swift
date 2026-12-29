extension Session
{
    var runAction: RunAction
    {
        switch phase
        {
        case .choosing, .failed: .make
        case .working: isPaused ? .resume : .pause
        case .finished: .trainMore
        }
    }

    var canRun: Bool
    {
        switch runAction
        {
        case .make: draft == nil && !isReading && photos.count >= 3 && (movies == nil || clipMemory.fits)
        case .pause, .resume: !isOpening
        case .trainMore: canTrainMore
        }
    }

    func run()
    {
        switch runAction
        {
        case .make: start()
        case .pause: pause()
        case .resume: resume()
        case .trainMore: trainMore()
        }
    }

    var canCancel: Bool { isReading || isWorking && !isOpening }

    /// Ends whatever is going on.
    func stopWork()
    {
        if isReading
        {
            stopReading()
        }
        else
        {
            askToCancel()
        }
    }
}
