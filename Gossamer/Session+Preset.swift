/// Settings that go together
extension Session
{
    /// The preset that all settings are those of, or nil if none.
    var preset: Preset?
    {
        get { Preset.allCases.first(where: isUsing) }
        set
        {
            guard let values = newValue?.values else
            {
                return
            }
            (size, matches, retries) = (values.size, values.matches, values.retries)
            if movies == nil
            {
                stepsPerPhoto = values.stepsPerPhoto
            }
            else
            {
                stepsPerFrame = values.stepsPerFrame
            }
        }
    }

    /// Whether `matches` and `retries` change anything: known cameras aren't looked for, and those on stands are always compared in full.
    var choosesMatching: Bool
    {
        movies == nil ? given == nil : camerasMove && given?.reconstruction.paths.isEmpty != false
    }

    private func isUsing(_ preset: Preset) -> Bool
    {
        let values = preset.values
        let hasSteps = movies == nil ? stepsPerPhoto == values.stepsPerPhoto : stepsPerFrame == values.stepsPerFrame
        let hasMatching = !choosesMatching || (matches, retries) == (values.matches, values.retries)
        return size == values.size && hasSteps && hasMatching
    }
}
