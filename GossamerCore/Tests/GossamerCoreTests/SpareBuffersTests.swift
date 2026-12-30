import Metal
import Testing

@testable import GossamerCore

@Suite struct SpareBuffersTests
{
    let device = MTLCreateSystemDefaultDevice()!

    @Test func handsOutTheSmallestThatIsLargeEnough() throws
    {
        let spares = SpareBuffers(device: device, isEnabled: true)
        let buffers = try [1000, 1500, 1800].map { try #require(device.makeBuffer(length: $0)) }
        buffers.forEach(spares.keep)
        let taken = try spares.take(length: 1200)
        #expect(taken === buffers[1])
        #expect(spares.bytes == 2800)
    }

    /// Or small arrays would hold on to the memory of large ones.
    @Test func doesNotWasteMuchLargerOnes() throws
    {
        let spares = SpareBuffers(device: device, isEnabled: true)
        let large = try #require(device.makeBuffer(length: 100_000))
        spares.keep(large)
        let taken = try spares.take(length: 1000)
        #expect(taken !== large && taken.length >= 1000)
    }

    @Test func keepsNothingWhereMemoryIsShort() throws
    {
        let buffer = try #require(device.makeBuffer(length: 1000))
        for spares in [SpareBuffers(device: device, isEnabled: false), SpareBuffers(device: device, isEnabled: true, mostAllocated: 0)]
        {
            #expect(!spares.hasRoom)
            spares.keep(buffer)
            #expect(spares.bytes == 0)
        }
    }

    @Test func allocatesJustEnoughWithoutReuse() throws
    {
        #expect(try SpareBuffers(device: device, isEnabled: false).take(length: 1000).length == 1000)
    }
}
