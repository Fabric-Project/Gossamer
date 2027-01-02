import AVFoundation
import Foundation
import Testing

@testable import GossamerCore

@Suite(.serialized) struct ImportTests
{
    /// A gray movie without sound or timecode
    private static func movie(frames: Int) throws -> URL
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(
            mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 320, AVVideoHeightKey: 180])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        for i in 0..<frames
        {
            while !input.isReadyForMoreMediaData
            {
                usleep(1000)
            }
            var buffer: CVPixelBuffer?
            CVPixelBufferCreate(nil, 320, 180, kCVPixelFormatType_32BGRA, nil, &buffer)
            #expect(adaptor.append(try #require(buffer), withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 30)))
        }
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        try #require(writer.status == .completed)
        return url
    }

    @Test func silentMoviesLineUpByTheirFirstFrames() throws
    {
        let urls = try [60, 90, 75].map { try Self.movie(frames: $0) }
        defer { urls.forEach { try? FileManager.default.removeItem(at: $0) } }
        #expect(throws: GossamerError.self) { try MovieSet(urls) }
        let set = try MovieSet(urls, by: .firstFrames)
        #expect(set.starts == [0, 0, 0] && set.clocks == [.firstFrames, .firstFrames, .firstFrames])
        #expect(abs(set.length - 2) < 0.01)

        // The second one started 3 frames late, so the others are 3 frames in when it starts.
        let nudged = try #require(set.nudging(1, by: 3))
        #expect(zip(nudged.starts, [0.1, 0, 0.1]).allSatisfy { abs($0 - $1) < 1e-3 } && nudged.nudges == [0, 3, 0])
        #expect(abs(nudged.length - 1.9) < 0.01)
        let back = try #require(nudged.nudging(1, by: -3))
        #expect(back.starts.allSatisfy { abs($0) < 1e-3 } && back.nudges == [0, 0, 0])
        #expect(set.nudging(1, by: 100) == nil)
    }

    @Test func checkTellsWhatCanBeMade() throws
    {
        let urls = try [30, 30, 30].map { try Self.movie(frames: $0) }
        defer { urls.forEach { try? FileManager.default.removeItem(at: $0) } }
        let all = ImportCheck(urls + [urls[0]])
        #expect(all.movies.count == 3 && all.movies[0].width == 320 && !all.movies[0].hasSound && !all.movies[0].hasTimecode)
        #expect(all.obstacle(to: .moving) == nil && all.obstacle(to: .still) == nil)
        let two = ImportCheck(Array(urls.prefix(2)))
        #expect(two.obstacle(to: .moving) != nil && two.obstacle(to: .still) == nil)
        #expect(ImportCheck([]).obstacle(to: .still) != nil)
    }
}
