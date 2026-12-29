import Dispatch
import Metal

extension PictureFile
{
    /// A picture on its way to memory
    final class Reading: @unchecked Sendable
    { // `result` is written once, before the group is left.
        private let group = DispatchGroup()
        private var result: Result<MTLBuffer, any Error>?

        init(on queue: DispatchQueue, _ read: @escaping @Sendable () throws -> MTLBuffer)
        {
            queue.async(group: group) { self.result = Result { try read() } }
        }

        func finish() throws -> MTLBuffer
        {
            group.wait()
            return try result!.get()
        }
    }
}
