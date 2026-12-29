/// What the main button does
enum RunAction
{
    case make, pause, resume, trainMore

    var title: String
    {
        switch self
        {
        case .make: "Make Splat"
        case .pause: "Pause"
        case .resume: "Resume"
        case .trainMore: "Train More"
        }
    }

    var symbol: String { self == .pause ? "pause.fill" : "play.fill" }
}
