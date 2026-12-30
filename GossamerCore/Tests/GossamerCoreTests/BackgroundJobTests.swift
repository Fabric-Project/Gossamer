import Foundation
import Testing

@testable import GossamerCore

@Suite struct BackgroundJobTests
{
    @Test func handsOverItsResult() throws
    {
        let job = BackgroundJob { 6 * 7 }
        #expect(try job.valueUnlessFailed() == 42)
    }

    /// Whoever asked then does the work without help.
    @Test func hasNoValueIfTheWorkFailed() throws
    {
        let job = BackgroundJob<Int> { throw GossamerError.gpu("no memory") }
        #expect(try job.valueUnlessFailed() == nil)
    }

    @Test func stopsWithTheJobThatStartedIt() throws
    {
        let job = Interruption.$check.withValue({ throw InterruptionTests.Stop() }) {
            BackgroundJob<Int> {
                try Interruption.check()
                return 1
            }
        }
        #expect(throws: InterruptionTests.Stop.self) { try job.valueUnlessFailed() }
    }

    /// Nothing may still run on the GPU once a job was stopped.
    @Test func cancelingWaitsForTheWorkToEnd() throws
    {
        let hasStarted = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var hasEnded = false
        let job = BackgroundJob<Int> {
            defer { hasEnded = true }
            hasStarted.signal()
            while true
            {
                try Interruption.check()
                usleep(1000)
            }
        }
        hasStarted.wait()
        job.cancel()
        #expect(hasEnded)
        #expect(throws: CancellationError.self) { try job.valueUnlessFailed() }
    }
}
