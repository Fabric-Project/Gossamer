extension ColorMatch
{
    /// How bright details look in the photos that show them, one detail after another
    struct Details: Sendable
    {
        var samples: [Sample] = []
        /// Where each detail's samples start, and where the last one's end
        private var starts = [0]

        var count: Int { starts.count - 1 }

        func range(ofDetail detail: Int) -> Range<Int>
        {
            starts[detail]..<starts[detail + 1]
        }

        /// Makes a detail of the samples since the last one, or drops them if there are fewer than two.
        mutating func finishDetail()
        {
            if samples.count - starts.last! >= 2
            {
                starts.append(samples.count)
            }
            else
            {
                samples.removeLast(samples.count - starts.last!)
            }
        }
    }
}
