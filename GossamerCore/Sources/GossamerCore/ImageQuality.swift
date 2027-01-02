import Foundation

/// How close a render is to a photo, measured as InstantGS and 3DGS do.
public struct ImageQuality: Sendable
{
    public var psnr: Double
    public var ssim: Double

    /// Leaves out what `reference` doesn't show.
    public init(_ image: Photo, _ reference: Photo)
    {
        precondition(image.width == reference.width && image.height == reference.height)
        let shownPixels = (0..<reference.width * reference.height).filter { reference.rgba[$0 * 4 + 3] != 0 }
        let blur = GaussianBlur(width: image.width, height: image.height)
        var squaredError = 0.0
        var similarity = 0.0

        for channel in 0..<3
        {
            let expected = Self.values(of: channel, in: reference)
            let rendered = Self.values(of: channel, in: image, at: shownPixels, elsewhere: expected)
            squaredError += Self.squaredError(rendered, expected)
            similarity += Self.structuralSimilarity(rendered, expected, at: shownPixels, blur)
        }

        let valueCount = Double(3 * max(shownPixels.count, 1))
        psnr = -10 * log10(squaredError / valueCount)
        ssim = similarity / valueCount
    }

    /// Of each image compared with its reference, several at a time
    public static func all(_ images: [Photo], _ references: [Photo]) -> [ImageQuality]
    {
        precondition(images.count == references.count)
        return concurrentValues(images.count) { ImageQuality(images[$0], references[$0]) }
    }

    private static func values(of channel: Int, in photo: Photo) -> [Float]
    {
        (0..<photo.width * photo.height).map { Float(photo.rgba[$0 * 4 + channel]) / 255 }
    }

    private static func values(of channel: Int, in photo: Photo, at pixels: [Int], elsewhere background: [Float]) -> [Float]
    {
        var values = background
        for pixel in pixels
        {
            values[pixel] = Float(photo.rgba[pixel * 4 + channel]) / 255
        }
        return values
    }

    private static func squaredError(_ rendered: [Float], _ expected: [Float]) -> Double
    {
        zip(rendered, expected).reduce(0.0) { $0 + Double(($1.0 - $1.1) * ($1.0 - $1.1)) }
    }

    /// The sum over `pixels`
    private static func structuralSimilarity(_ rendered: [Float], _ expected: [Float], at pixels: [Int], _ blur: GaussianBlur) -> Double
    {
        let renderedMean = blur.apply(to: rendered)
        let expectedMean = blur.apply(to: expected)
        let renderedSquare = blur.apply(to: rendered.map { $0 * $0 })
        let expectedSquare = blur.apply(to: expected.map { $0 * $0 })
        let product = blur.apply(to: zip(rendered, expected).map { $0 * $1 })

        var sum = 0.0
        for pixel in pixels
        {
            let meanProduct = renderedMean[pixel] * expectedMean[pixel]
            let meanSquares = renderedMean[pixel] * renderedMean[pixel] + expectedMean[pixel] * expectedMean[pixel]
            let covariance = product[pixel] - meanProduct
            let variances = renderedSquare[pixel] + expectedSquare[pixel] - meanSquares
            sum += Double((2 * meanProduct + 0.0001) * (2 * covariance + 0.0009) / ((meanSquares + 0.0001) * (variances + 0.0009)))
        }
        return sum
    }
}
