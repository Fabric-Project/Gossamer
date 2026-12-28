import AVFoundation
import Metal
import Synchronization

/// Limits how many movies decode at once, so that many of them don't fill the memory with frames that nobody needs yet.
actor Decoders
{
    static let shared = Decoders(8)

    private var free: Int
    private var waiting: [CheckedContinuation<Void, Never>] = []

    init(_ count: Int)
    {
        free = count
    }

    private func take() async
    {
        if free > 0
        {
            free -= 1
        }
        else
        {
            await withCheckedContinuation { waiting.append($0) }
        }
    }

    private func give()
    {
        if waiting.isEmpty
        {
            free += 1
        }
        else
        {
            waiting.removeFirst().resume()
        }
    }

    /// Runs `body` once there is a decoder for it. `body` must not ask for another.
    nonisolated func use<T: Sendable>(_ body: @Sendable () async throws -> T) async throws -> T
    {
        await take()
        do
        {
            let result = try await body()
            await give()
            return result
        }
        catch
        {
            await give()
            throw error
        }
    }
}
