import GossamerCore

/// The settings that go into a folder with saved cameras, by name
extension Session
{
    var savedSettings: [String: Double]
    {
        [
            "size": Double(TrainingSize.allCases.firstIndex(of: size)!), "stepsPerPhoto": stepsPerPhoto, "stepsPerFrame": stepsPerFrame,
            "degree": Double(degree), "density": density, "retries": Double(retries),
            "matches": Double(MatchCount.allCases.firstIndex(of: matches)!), "holdsOut": holdsOut ? 1 : 0, "clipStart": clipStart, "clipLength": clipLength,
            "camerasMove": camerasMove ? 1 : 0
        ]
    }

    /// Ignores what is missing or makes no sense.
    func useSettings(_ saved: [String: Double])
    {
        func value(_ name: String, _ range: ClosedRange<Double>) -> Double?
        {
            saved[name].flatMap { range.contains($0) ? $0 : nil }
        }
        size = value("size", 0...Double(TrainingSize.allCases.count - 1)).map { TrainingSize.allCases[Int($0)] } ?? size
        matches = value("matches", 0...Double(MatchCount.allCases.count - 1)).map { MatchCount.allCases[Int($0)] } ?? matches
        stepsPerPhoto = value("stepsPerPhoto", 0.01...TrainingOptions.mostStepsPerPhotoOfPlenty) ?? stepsPerPhoto
        stepsPerFrame = value("stepsPerFrame", 0.01...MovieSettings.mostStepsPerFrame) ?? stepsPerFrame
        degree = value("degree", 0...3).map { Int($0) } ?? degree
        density = value("density", 0...1) ?? density
        retries = value("retries", 0...2).map { Int($0) } ?? retries
        holdsOut = value("holdsOut", 0...1).map { $0 == 1 } ?? holdsOut
        camerasMove = value("camerasMove", 0...1).map { $0 == 1 } ?? camerasMove
        if let movies
        {
            clipLength = value("clipLength", 0.1...max(movies.length, 0.1)) ?? clipLength
            clipStart = value("clipStart", 0...max(movies.length - clipLength, 0)) ?? clipStart
        }
    }
}
