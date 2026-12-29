import Foundation

/// Lets a job be stopped in the middle of long work, without handing a callback through everything.
public enum Interruption
{
    /// Throws once the job that this thread works on was stopped. Threads that help it don't inherit this, so hand it to them.
    @TaskLocal public static var check: @Sendable () throws -> Void = {}
    /// The time for telling how long work takes. Stands still while the job is paused.
    @TaskLocal public static var clock: @Sendable () -> Date = { Date() }
}
