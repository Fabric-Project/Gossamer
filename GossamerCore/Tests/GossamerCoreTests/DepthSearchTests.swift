import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

/// Five cameras side by side look at a wall 5 away, with a board 3 away in front of it.
struct DepthSearchTests
{
    private static let width = 480, height = 320
    private static let cells = 400

    /// How far away a camera sees something, and which cell of the pattern there
    private static func look(_ camera: Camera, _ x: Int, _ y: Int) -> (depth: Float, place: SIMD2<Float>, isBoard: Bool)
    {
        let ray = (SIMD2(Float(x), Float(y)) + 0.5 - camera.center) / camera.focal
        let board = ray * 3 + SIMD2(camera.position.x, camera.position.y)
        return abs(board.x) < 0.5 && abs(board.y) < 0.5
            ? (3, board, true) : (5, ray * 5 + SIMD2(camera.position.x, camera.position.y), false)
    }

    private static func photos(_ gpu: GPU, isPlain: Bool = false) throws -> [TrainingPhoto]
    {
        var random = SeededRandom(state: 3)
        let pattern = (0..<2 * cells * cells).map { _ in UInt8.random(in: 30...220, using: &random) }
        return try (0..<5).map { i in
            let camera = Camera(
                rotation: ([1, 0, 0], [0, 1, 0], [0, 0, 1]), translation: [0.6 - 0.3 * Float(i), 0, 0], focal: [400, 400], center: [240, 160],
                width: width, height: height)
            let pixels = (0..<width * height).map { k -> SIMD4<UInt8> in
                let (_, place, isBoard) = look(camera, k % width, k / width)
                let cell = SIMD2<Int>((place * 25).rounded(.down)) &+ cells / 2
                let value = isPlain ? 128 : pattern[(isBoard ? cells * cells : 0) + cell.y * cells + cell.x]
                return SIMD4(value, value, value, 255)
            }
            let buffer = try #require(gpu.device.makeBuffer(bytes: pixels, length: pixels.count * 4))
            return TrainingPhoto(image: PixelImage(pixels: buffer, width: width, height: height), camera: camera)
        }
    }

    /// Few points on the wall and the board, as matching would leave them
    private static let matched: [ColmapScene.Point] = (0..<200).map { k in
        let isBoard = k % 4 == 0
        let spread: Float = isBoard ? 0.1 : 0.3
        return .init(
            position: [(Float(k % 20) / 10 - 1) * spread, (Float(k / 20) / 5 - 1) * spread, isBoard ? 3 : 5], color: .zero)
    }

    @Test func findsTheWallAndTheBoard() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let search = try DepthSearch(gpu: gpu, processor: try ImageProcessor(gpu: gpu))
        let points = try search.points(try Self.photos(gpu), matched: Self.matched).map(\.position)
        let board = points.filter { abs($0.z - 3) < 0.06 }
        let wall = points.filter { abs($0.z - 5) < 0.1 }
        #expect(board.count > 50 && wall.count > 200, "\(board.count) \(wall.count)")
        #expect(board.count + wall.count >= points.count * 98 / 100, "\(points.count)")
        #expect(board.allSatisfy { abs($0.x) < 0.55 && abs($0.y) < 0.55 })
    }

    @Test func findsNothingWherePhotosShowNothing() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let search = try DepthSearch(gpu: gpu, processor: try ImageProcessor(gpu: gpu))
        #expect(try search.points(try Self.photos(gpu, isPlain: true), matched: Self.matched).isEmpty)
    }
}
