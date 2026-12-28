extension CameraRefiner
{
    /// Sets of photos that hold together, largest first: each photo sees at least 20 points that two others in the set also
    /// see. `points` lists the photos that see each point.
    static func rigidGroups(_ count: Int, _ points: [[Int]], shared: Int = 20) -> [Set<Int>]
    {
        RigidGroupFinder(count, points, needed: shared).groups()
    }
}
