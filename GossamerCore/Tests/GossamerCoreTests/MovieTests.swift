import AVFoundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// Movies made of Truck's photos, which are frames of a real movie themselves.
@Suite(.serialized, .enabled(if: Benchmark.isDownloaded)) struct MovieTests
{
    static let folder = Benchmark.root.appending(path: "tandt_db/tandt/truck/images")

    /// Writes one frame per entry at 30 per second. `isBlurred` smears the photo sideways, as a shaken camera would.
    static func movie(_ frames: [(photo: Int, isBlurred: Bool)]) throws -> URL
    {
        let names = PhotoInfo.collect([folder]).photos.map(\.url)
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).mov")
        let w = 978
        let h = 546
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(
            mediaType: .video,
            outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: w, AVVideoHeightKey: h,
                AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 60_000_000]
            ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        for (i, frame) in frames.enumerated()
        {
            try autoreleasepool {
                while !input.isReadyForMoreMediaData
                {
                    usleep(1000)
                }
                var buffer: CVPixelBuffer?
                CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, nil, &buffer)
                CVBufferSetAttachments(
                    buffer!,
                    [
                        kCVImageBufferColorPrimariesKey: kCVImageBufferColorPrimaries_ITU_R_709_2,
                        kCVImageBufferTransferFunctionKey: kCVImageBufferTransferFunction_sRGB,
                        kCVImageBufferYCbCrMatrixKey: kCVImageBufferYCbCrMatrix_ITU_R_709_2
                    ] as CFDictionary, .shouldPropagate)
                CVPixelBufferLockBaseAddress(buffer!, [])
                let context = CGContext(
                    data: CVPixelBufferGetBaseAddress(buffer!), width: w, height: h, bitsPerComponent: 8,
                    bytesPerRow: CVPixelBufferGetBytesPerRow(buffer!),
                    space: CGColorSpace(name: CGColorSpace.sRGB)!,
                    bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
                let source = try #require(CGImageSourceCreateWithURL(names[frame.photo] as CFURL, nil))
                let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
                for k in 0..<(frame.isBlurred ? 12 : 1)
                {
                    context.setAlpha(1 / CGFloat(k + 1)) // The mean of all copies
                    context.draw(image, in: CGRect(x: k, y: 0, width: w, height: h))
                }
                CVPixelBufferUnlockBaseAddress(buffer!, [])
                #expect(adaptor.append(buffer!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 30)))
            }
        }
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        try #require(writer.status == .completed)
        return url
    }

    private func index(_ photo: PhotoInfo) -> Int
    {
        Int((photo.time!.seconds * 30).rounded())
    }

    @Test func picksSharpFramesAndSkipsPauses() throws
    {
        // Two of three frames are blurred, and the camera rests for two seconds at photo 20.
        var frames: [(photo: Int, isBlurred: Bool)] = (0..<20).flatMap { [($0, true), ($0, false), ($0, true)] }
        frames += [(photo: Int, isBlurred: Bool)](repeating: (20, false), count: 60)
        frames += (21..<40).flatMap { [($0, true), ($0, false), ($0, true)] }
        let url = try Self.movie(frames)
        defer { try? FileManager.default.removeItem(at: url) }
        var last = 0.0
        let (photos, unreadable) = try PhotoInfo.collect([url]) {
            #expect($0 >= last)
            last = $0
        }
        #expect(unreadable.isEmpty && last > 0.9)
        let picked = photos.map { frames[index($0)] }
        #expect(photos.count >= 30 && photos.count <= 45, "\(photos.count)")
        #expect(picked.filter(\.isBlurred).count == 0, "\(picked)")
        #expect(picked.filter { $0.photo == 20 }.count <= 2)
        #expect(zip(picked, picked.dropFirst()).allSatisfy { $1.photo - $0.photo <= 2 }, "\(picked.map(\.photo))")
        #expect(photos[0].width == 978 && photos[0].height == 546)

        // Another count picks others of the frames already seen.
        let few = PhotoInfo.collect([url], frames: 12).photos
        #expect((10...13).contains(few.count) && few.allSatisfy { !frames[index($0)].isBlurred }, "\(few.count)")
    }

    @Test func framesLookLikeTheirPhotos() throws
    {
        let url = try Self.movie((0..<24).map { ($0, false) })
        defer { try? FileManager.default.removeItem(at: url) }
        let photos = PhotoInfo.collect([url]).photos
        let set = try PhotoSet(photos, device: MTLCreateSystemDefaultDevice()!)
        let originals = PhotoInfo.collect([Self.folder]).photos
        let truth = try PhotoSet(photos.map { originals[index($0)] }, device: MTLCreateSystemDefaultDevice()!)
        var frames: [Photo] = []
        var sources: [Photo] = []
        try set.resized(Array(photos.indices), longestSide: 400) { frames += $0.map(\.image.photo) }
        try truth.resized(Array(photos.indices), longestSide: 400) { sources += $0.map(\.image.photo) }
        try #require(frames.count >= 12)
        for (a, b) in zip(frames, sources)
        {
            let count = min(a.rgba.count, b.rgba.count)
            let width = min(a.width, b.width)
            let height = min(a.height, b.height)
            #expect(count > 0 && abs(a.width - b.width) <= 1 && abs(a.height - b.height) <= 1)
            var sum = 0
            for y in 0..<height
            {
                for x in 0..<width
                {
                    for c in 0..<3
                    {
                        sum += abs(Int(a.rgba[(y * a.width + x) * 4 + c]) - Int(b.rgba[(y * b.width + x) * 4 + c]))
                    }
                }
            }
            #expect(Double(sum) / Double(width * height * 3) < 6)
        }
    }

    /// A movie whose middle is damaged is refused, instead of passing off old frames as new ones.
    @Test func refusesADamagedMovie() throws
    {
        let url = try Self.movie((0..<90).map { ($0, false) })
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(!PhotoInfo.collect([url]).photos.isEmpty)
        let handle = try FileHandle(forUpdating: url)
        let size = try handle.seekToEnd()
        try handle.seek(toOffset: size * 2 / 5)
        try handle.write(contentsOf: Data(repeating: 0xa5, count: Int(size / 5)))
        try handle.close()
        try FileManager.default.setAttributes([.modificationDate: Date() + 10], ofItemAtPath: url.path) // It was read before
        let (photos, unreadable) = PhotoInfo.collect([url])
        #expect(photos.isEmpty && unreadable == [url.lastPathComponent], "\(photos.count) frames")
    }

    /// iPhones put a short movie next to every Live Photo.
    /// Reading straight through gives the same frames as asking for each, in the same colors.
    @Test func readsStraightThrough() async throws
    {
        let given = ProcessInfo.processInfo.environment["GOSSAMER_MOVIE"].map { URL(fileURLWithPath: $0) }
        let url = try given ?? Self.movie((0..<20).map { ($0, false) })
        defer {
            if given == nil
            {
                try? FileManager.default.removeItem(at: url)
            }
        }
        let device = MTLCreateSystemDefaultDevice()!
        let times = [3, 4, 5, 5, 8, 14].map { CMTime(seconds: (Double($0) + 0.5) / 30, preferredTimescale: 600_000) }
        let asked = try Movie.timedFrames(url, times)
        let info = PhotoInfo(movie: url, time: times[0], width: asked[0].image.width, height: asked[0].image.height)
        let queue = try FrameQueue(info, at: times, capacity: 3, device: device)
        let read = try await queue.next(4) + queue.next(4)
        #expect(await queue.readsStraight)
        #expect(read.count == 6)
        for (one, other) in zip(read, asked)
        {
            let a = one.photo
            let b = try DecodedPhoto(other.image, info, device: device)
            #expect(abs(one.start - other.start) < 1e-4 && a.isBlueFirst)
            #expect(
                a.space.map { ColorTable.make(from: $0) } == b.space.map { ColorTable.make(from: $0) },
                "\(a.space.debugDescription) \(b.space.debugDescription)")
            // Through the GPU, as all of them go
            let processor = try ImageProcessor(gpu: GPU(device: device))
            let whole = ImageProcessor.View.crop(origin: .zero, size: [Float(a.width), Float(a.height)])
            let both = try processor.process([a, b].map { ($0, whole, a.width, a.height) }).map(\.photo.rgba)
            var sum = 0
            var most = 0
            for i in both[0].indices
            {
                let d = abs(Int(both[0][i]) - Int(both[1][i]))
                sum += d
                most = max(most, d)
            }
            #expect(Double(sum) / Double(both[0].count) < 0.6 && most < 16, "mean \(Double(sum) / Double(both[0].count)), most \(most)")
        }
    }

    /// Turned movies come as images. Nobody waits for longer than a stopped job.
    @Test func framesAreReadyBeforeTheyAreTaken() async throws
    {
        let url = try Self.movie((0..<12).map { ($0, false) })
        defer { try? FileManager.default.removeItem(at: url) }
        let device = MTLCreateSystemDefaultDevice()!
        let times = (0..<12).map { CMTime(seconds: (Double($0) + 0.5) / 30, preferredTimescale: 600_000) }
        let info = PhotoInfo(movie: url, time: times[0], width: 978, height: 546)
        let wrong = PhotoInfo(movie: url, time: times[0], width: 100, height: 100)
        let many = try (0..<6).map { _ in try FrameQueue(info, at: times, capacity: 5, device: device) } // More than decode at once
        let all = try await withThrowingTaskGroup(of: Int.self) { group in
            for queue in many
            {
                group.addTask { try await queue.next(7).count + queue.next(7).count }
            }
            return try await group.reduce(into: []) { $0.append($1) }
        }
        #expect(all == [Int](repeating: 12, count: 6))
        let images = try FrameQueue(wrong, at: times, capacity: 5, device: device)
        let taken = try await images.next(20)
        #expect(await !images.readsStraight)
        #expect(taken.count == 12)
        struct Stop: Error {}
        await #expect(throws: Stop.self) {
            try await Interruption.$check.withValue({ throw Stop() }) {
                _ = try await FrameQueue(info, at: times, capacity: 5, device: device).next(3)
            }
        }
    }

    /// Where a movie is damaged, its last good frame must not stand in for all that follow: a camera that seems frozen contradicts the others.
    @Test func aDamagedMovieGivesNoOldFrames() async throws
    {
        let url = try Self.movie((0..<90).map { ($0, false) })
        defer { try? FileManager.default.removeItem(at: url) }
        let handle = try FileHandle(forUpdating: url)
        let size = try handle.seekToEnd()
        try handle.seek(toOffset: size * 2 / 5)
        try handle.write(contentsOf: Data(repeating: 0xa5, count: Int(size / 5)))
        try handle.close()

        let device = MTLCreateSystemDefaultDevice()!
        let times = (0..<90).map { CMTime(seconds: (Double($0) + 0.5) / 30, preferredTimescale: 600_000) }
        let info = PhotoInfo(movie: url, time: times[0], width: 978, height: 546)
        let queue = try FrameQueue(info, at: times, capacity: 5, device: device)
        var starts: [Double] = []
        await #expect(throws: (any Error).self) {
            while starts.count < 90
            {
                starts += try await queue.next(1).map(\.start)
            }
        }
        #expect(zip(starts, times).allSatisfy { abs($0 - $1.seconds) < 0.02 }, "\(starts.suffix(5))")
        #expect(starts.count > 10 && starts.count < 60, "\(starts.count) good frames")
    }

    @Test func foldersOfPhotosIgnoreTheirMovies() throws
    {
        let folder = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let movie = try Self.movie((0..<12).map { ($0, false) })
        try FileManager.default.moveItem(at: movie, to: folder.appending(path: "a.mov"))
        #expect(PhotoInfo.collect([folder]).photos.allSatisfy { $0.time != nil } && !PhotoInfo.collect([folder]).photos.isEmpty)
        try FileManager.default.copyItem(at: Self.folder.appending(path: "000001.jpg"), to: folder.appending(path: "a.jpg"))
        let both = PhotoInfo.collect([folder]).photos
        #expect(both.count == 1 && both[0].time == nil)
        let frames = PhotoInfo.collect([folder.appending(path: "a.mov")]).photos
        #expect(
            PhotoInfo.collect([folder.appending(path: "a.mov"), folder], adding: frames).photos.count == frames.count + 1, "nothing twice")
    }

    @Test(.enabled(if: Benchmark.hasModel)) func moviesFindTheirCameras() throws
    {
        let frames = (0..<125).flatMap { [($0 * 2, true), ($0 * 2, false)] }
        let url = try Self.movie(frames)
        defer { try? FileManager.default.removeItem(at: url) }
        let photos = PhotoInfo.collect([url]).photos
        #expect(photos.count >= 60 && photos.count <= 250, "\(photos.count)")
        let found = try SplatJob(device: MTLCreateSystemDefaultDevice()!, photos: photos, model: Benchmark.model).findCameras()
        #expect(found.unplaced.count <= 3, "\(found.unplaced.count) of \(photos.count)")
        let scene = try ColmapScene(folder: RefineTests.folder, images: "images", holdOut: false)
        let names = PhotoInfo.collect([Self.folder]).photos.map(\.url.lastPathComponent)
        let known = Dictionary(uniqueKeysWithValues: scene.train.map { ($0.url.lastPathComponent, $0.camera) })
        let comparison = PoseComparison(
            estimated: found.shots.map { aimed($0.camera) }, reference: found.shots.map { known[names[frames[index(photos[$0.photo])].0]]! }
        )
        #expect(comparison.rotationErrors.max()! < 0.6 && comparison.positionErrors.max()! < 0.02, "\(comparison)")
    }
}
