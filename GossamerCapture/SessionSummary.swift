/// What the camera screen says about the session.
struct SessionSummary: Equatable
{
    let name: String
    /// The one that is recorded, or comes next. A phone that follows only knows it once it began.
    let take: Int?
    /// What to do or to wait for
    let hint: String?

    var title: String { take.map { "\(name) · Take \($0)" } ?? name }
}
