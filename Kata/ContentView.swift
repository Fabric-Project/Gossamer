import KataCore
import Metal
import SwiftUI

/// Placeholder until scenes load from disk: renders a generated splat ball with KataCore.
struct ContentView: View {
    @State private var result: Result<Preview, Error>?

    var body: some View {
        Group {
            switch result {
            case .success(let preview):
                VStack {
                    Image(decorative: preview.image, scale: 1).resizable().scaledToFit()
                    Text(preview.caption).font(.callout).foregroundStyle(.secondary)
                }
            case .failure(let error):
                ContentUnavailableView("Cannot render", systemImage: "exclamationmark.triangle",
                                       description: Text(String(describing: error)))
            case nil:
                ProgressView()
            }
        }
        .padding()
        .frame(minWidth: 640, minHeight: 480)
        .task { result = await Task.detached { Result { try Preview.make() } }.value }
    }
}

struct Preview: @unchecked Sendable { // CGImage is immutable.
    let image: CGImage
    let caption: String

    static func make() throws -> Preview {
        guard let device = MTLCreateSystemDefaultDevice() else { throw KataError.unsupportedDevice("no Metal device") }
        let rasterizer = try Rasterizer(device: device)
        let camera = Camera(translation: [0, 0, 3], focal: [900, 900], center: [480, 320], width: 960, height: 640)
        let splats = ball(count: 100_000)
        let pixels = try rasterizer.render(splats, camera: camera, settings: RenderSettings())
        let milliseconds = rasterizer.timings.reduce(0) { $0 + $1.seconds } * 1000

        var bytes = [UInt8]()
        bytes.reserveCapacity(pixels.count * 4)
        for pixel in pixels {
            for channel in 0..<3 { bytes.append(UInt8(min(max(pixel[channel], 0), 1) * 255 + 0.5)) }
            bytes.append(255)
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let image = CGImage(width: camera.width, height: camera.height, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: camera.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
        else { throw KataError.gpu("cannot create the preview image") }
        return Preview(image: image, caption: "\(splats.count.formatted()) splats · "
            + "\(milliseconds.formatted(.number.precision(.fractionLength(1)))) ms on \(device.name)")
    }

    /// Splats on a unit sphere (Fibonacci spiral), flattened against its surface and colored by direction.
    private static func ball(count: Int) -> [Splat] {
        (0..<count).map { i in
            let y = 1 - 2 * (Float(i) + 0.5) / Float(count), radius = sqrt(1 - y * y)
            let angle = Float(i) * 2.3999632
            let normal = SIMD3(radius * cos(angle), y, radius * sin(angle))
            // Rotation that takes +z to the normal.
            let rotation = SIMD4(1 + normal.z, -normal.y, normal.x, 0)
            return Splat(position: normal, logScale: [-5.3, -5.3, -7], rotation: rotation, opacityLogit: 2, dc: normal * 1.4)
        }
    }
}
