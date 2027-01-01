import Foundation

extension FileHandle
{
    /// The next bytes, at most `count`, or nil at the end.
    ///
    /// `read(upToCount:)` alone leaves each piece in memory until the thread has time to clean up. In a loop that is never, so a movie of 4 GB took 4 GB,
    /// and iOS ended the app.
    func piece(_ count: Int) throws -> Data?
    {
        try autoreleasepool {
            guard let data = try read(upToCount: count), !data.isEmpty else
            {
                return nil
            }
            return data
        }
    }
}
