import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite struct SplatFileReaderTests
{
    private let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).ply")

    @Test(arguments: [0, 1, 2, 3]) func readsWhatWasWritten(degree: Int) throws
    {
        defer { try? FileManager.default.removeItem(at: url) }
        let geometry = RasterizerTests.scene(count: 50).flatMap(\.floats)
        let rest = RasterizerTests.keptRest(count: 50)
        try SplatModel(device: MTLCreateSystemDefaultDevice()!, geometry: geometry, rest: rest).writePLY(to: url, degree: degree)

        let file = try SplatFileReader(url: url)
        #expect(file.count == 50 && file.degree == degree)
        #expect(file.geometry() == geometry)
        let kept = 3 * degree * (degree + 2)
        let expected = rest.enumerated().map { $0.offset % SplatModel.restCount < kept ? $0.element : 0 }
        #expect(file.harmonics() == expected)
    }

    @Test func refusesDamagedFiles() throws
    {
        defer { try? FileManager.default.removeItem(at: url) }
        let geometry = RasterizerTests.scene(count: 5).flatMap(\.floats)
        try SplatModel(device: MTLCreateSystemDefaultDevice()!, geometry: geometry, rest: nil).writePLY(to: url)
        let whole = try Data(contentsOf: url)
        for bad in [Data(), Data("ply\n".utf8), whole.dropLast(4), whole + Data(count: 4)]
        {
            try bad.write(to: url)
            #expect(throws: GossamerError.self) { try SplatFileReader(url: url) }
        }
    }

    /// Opened again, a splat looks as it did.
    @Test func looksTheSame() throws
    {
        defer { try? FileManager.default.removeItem(at: url) }
        let device = MTLCreateSystemDefaultDevice()!
        var options = TrainingOptions()
        options.degree = 3
        let trainer = try Trainer(
            gpu: GPU(device: device), photos: [], splats: RasterizerTests.scene(count: 200), motion: nil, options: options)
        try trainer.write(to: url)
        let opened = try Trainer(device: device, splatFile: url)
        #expect(opened.splatCount == 200)
        let camera = opened.outside.camera(width: 96, height: 96)
        let before = try trainer.render(camera).rgba
        #expect(try opened.render(camera).rgba == before)
        #expect(Set(before).count > 2, "The splats should be in view")
    }

    @Test func viewpointSurvivesSaving() throws
    {
        let orbit = Orbit(around: [[0, 0, 0], [1, 2, 3], [2, 1, 0]])
        #expect(try JSONDecoder().decode(Orbit.self, from: JSONEncoder().encode(orbit)) == orbit)
    }
}
