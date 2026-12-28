@testable import GossamerCore
import Metal
import Testing

@Suite struct InterruptionTests {
    private struct Stop: Error {}

    @Test func aStoppedJobStartsNoMoreWorkOnTheGPU() throws {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        var runs = 0
        try gpu.run("before") { _ in runs += 1 }
        Interruption.$check.withValue({ throw Stop() }) {
            #expect(throws: Stop.self) { try gpu.run("stopped") { _ in runs += 1 } }
        }
        try gpu.run("after") { _ in runs += 1 }
        #expect(runs == 2)
    }
}
