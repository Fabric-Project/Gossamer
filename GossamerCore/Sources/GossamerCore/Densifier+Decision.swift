extension Densifier
{
    /// What to do with one splat
    struct Decision
    {
        var prune = false
        var clone = false
        var split = false
        /// Loss increase expected from removing the splat, if it may be removed
        var score: Float = .infinity
    }
}
