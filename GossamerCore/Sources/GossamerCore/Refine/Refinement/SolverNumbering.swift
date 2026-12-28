/// How `BundleAdjuster` numbers photos: only placed ones, and all parts of a fisheye photo as one.
struct SolverNumbering
{
    /// Per photo, its number in the solver
    private(set) var numbers: [Int]
    /// Per number in the solver, the first photo of it
    private(set) var photos: [Int] = []
    /// Per number in the solver, which are turned as one
    private(set) var rigs: [Int] = []

    init(placed: [Int], photoCount: Int, groupOf: [Int], isWhole: (Int) -> Bool)
    {
        numbers = [Int](repeating: 0, count: photoCount)
        var numberOfGroup: [Int: Int] = [:]
        var rigOfGroup: [Int: Int] = [:]
        for photo in placed
        {
            let group = groupOf[photo]
            if isWhole(group), let known = numberOfGroup[group]
            {
                numbers[photo] = known
                continue
            }
            numbers[photo] = photos.count
            numberOfGroup[group] = photos.count
            photos.append(photo)
            let rig = rigOfGroup[group] ?? rigOfGroup.count
            rigOfGroup[group] = rig
            rigs.append(rig)
        }
    }
}
