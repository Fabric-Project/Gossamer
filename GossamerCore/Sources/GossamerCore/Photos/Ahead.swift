import AVFoundation
import Metal
import Synchronization

/// Results of slow work in order, begun before they are asked for. For threads that may block, such as the one that feeds the GPU.
final class Ahead<Value: Sendable>
{
    private var tasks: [Task<Value, any Error>] = [], begun = 0
    private let count: Int, body: @Sendable (Int) async throws -> Value

    /// Works on the next `ahead` results while one is used.
    init(_ count: Int, ahead: Int = 1, _ body: @escaping @Sendable (Int) async throws -> Value)
    {
        self.count = count
        self.body = body
        for _ in 0..<ahead
        {
            begin()
        }
    }

    deinit
    {
        for task in tasks
        {
            task.cancel()
        }
    }

    private func begin()
    {
        guard begun < count else
        {
            return
        }
        let i = begun
        let body = body
        tasks.append(Task { try await body(i) })
        begun += 1
    }

    func next() throws -> Value
    {
        let task = tasks.removeFirst()
        defer { begin() }
        return try Movie.wait { try await task.value }
    }
}
