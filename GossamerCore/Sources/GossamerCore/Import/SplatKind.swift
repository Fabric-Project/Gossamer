/// What can be made of photos and movies
public enum SplatKind: String, CaseIterable, Sendable
{
    /// 3DGS: one scene that stands still
    case still
    /// 4DGS: a moment that plays
    case moving
}
