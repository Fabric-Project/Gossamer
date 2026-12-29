/// How the phone is held, by where gravity pulls. For iOS before 17, which doesn't tell how to turn pictures upright.
struct HeldTurn
{
    /// How often frames of the rear cameras must be turned a quarter clockwise. Upright until something else is sure
    private(set) var quarters = 1

    /// `x` points to the right of the screen, `y` to its top, and 1 is all of gravity. Keeps the last turn while the phone lies flat or is held diagonally.
    mutating func feel(x: Double, y: Double)
    {
        let strongest = max(abs(x), abs(y))
        guard strongest > 0.4, strongest > 1.2 * min(abs(x), abs(y)) else
        {
            return
        }
        if abs(y) > abs(x)
        {
            quarters = y < 0 ? 1 : 3
        }
        else
        {
            quarters = x < 0 ? 0 : 2
        }
    }
}
