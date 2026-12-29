import os

/// A value that one thread at a time may use. Like Swift's `Mutex`, which needs iOS 18.
public final class Locked<Value>: @unchecked Sendable
{
    private let state: OSAllocatedUnfairLock<Value>

    public init(_ value: sending Value)
    {
        state = OSAllocatedUnfairLock(uncheckedState: value)
    }

    public func withLock<Result>(_ body: (inout Value) throws -> Result) rethrows -> Result
    {
        try state.withLockUnchecked(body)
    }
}
