extension TrainingState
{
    /// Which splats the new ones come from. `order` counts through the survivors, then through the children.
    struct RebuildPlan: Sendable
    {
        var survivors: [Int32]
        var children: [Child]
        var order: [Int32]
    }
}
