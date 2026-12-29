import Foundation

extension String
{
    /// As many whole characters from the start as fit into so many bytes
    func shortened(toBytes limit: Int) -> String
    {
        var short = self
        while short.utf8.count > limit
        {
            short.removeLast()
        }
        return short
    }
}
