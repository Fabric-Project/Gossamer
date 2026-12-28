/// Goes through examples in random order, again and again.
struct ExampleBatches
{
    private let count: Int
    private var random: SeededRandom
    private var stack: [Int] = []

    init(count: Int, random: SeededRandom)
    {
        self.count = count
        self.random = random
    }

    /// The numbers of the next `size` examples
    mutating func next(_ size: Int) -> [Int]
    {
        var batch: [Int] = []
        while batch.count < size
        {
            if stack.isEmpty
            {
                stack = Array(0..<count).shuffled(using: &random)
            }
            batch.append(stack.removeLast())
        }
        return batch
    }
}
