import Foundation
import os

/// Work on a thread of its own, while the caller does something else. It stops and pauses together with the job that started it.
final class BackgroundJob<Value>: @unchecked Sendable // `result` is only read once the work has ended.
{
    private let running = DispatchGroup()
    private let isCanceled = OSAllocatedUnfairLock(initialState: false)
    private var result: Result<Value, any Error>?

    init(_ work: @escaping () throws -> Value)
    {
        nonisolated(unsafe) let work = work
        let checkCaller = Interruption.check
        let clock = Interruption.clock
        running.enter()
        Thread.detachNewThread { [self] in
            Thread.current.qualityOfService = .userInitiated
            let check: @Sendable () throws -> Void = { [isCanceled] in
                guard !isCanceled.withLock({ $0 }) else
                {
                    throw CancellationError()
                }
                try checkCaller()
            }
            result = autoreleasepool {
                Interruption.$check.withValue(check) { Interruption.$clock.withValue(clock) { Result { try work() } } }
            }
            running.leave()
        }
    }

    /// Waits for the work. Nil if it failed, for lack of memory for example, so that the caller can do it without anything else going on.
    /// Throws if the job was stopped.
    func valueUnlessFailed() throws -> Value?
    {
        running.wait()
        do
        {
            return try result!.get()
        }
        catch is GossamerError
        {
            return nil
        }
    }

    /// Stops the work at its next step, and waits until it has ended.
    func cancel()
    {
        isCanceled.withLock { $0 = true }
        running.wait()
    }
}
