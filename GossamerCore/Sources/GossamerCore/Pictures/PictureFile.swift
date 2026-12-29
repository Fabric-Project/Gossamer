import Foundation
import Metal

/// Keeps pictures in a temporary file, for thousands of them don't fit in memory, and training needs only a few at a time.
///
/// Nobody else sees the file, and the system deletes it once this is gone, even after a crash. Used by one thread at a time.
final class PictureFile: @unchecked Sendable
{
    /// Bytes to leave free on the disk
    private static let reserve = 10_000_000_000

    private let device: MTLDevice
    private let descriptor: Int32
    private var end = 0
    private let queue = DispatchQueue(label: "Gossamer.PictureFile", qos: .userInitiated, attributes: .concurrent)
    private var ahead: [Place: Reading] = [:]

    init(device: MTLDevice) throws
    {
        self.device = device
        let path = Self.folder.appending(path: "gossamer-pictures-\(UUID().uuidString)").path
        descriptor = open(path, O_RDWR | O_CREAT | O_EXCL, 0o600)
        guard descriptor >= 0 else
        {
            throw Self.failure("made")
        }
        unlink(path) // It stays until it is closed.
    }

    deinit
    {
        close(descriptor)
    }

    // MARK: Room on the disk

    private static var folder: URL { FileManager.default.temporaryDirectory }

    static func hasRoom(for bytes: Int) -> Bool
    {
        let free = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        return hasRoom(for: bytes, free: free ?? 0)
    }

    static func hasRoom(for bytes: Int, free: Int) -> Bool
    {
        bytes + reserve <= free
    }

    // MARK: Pictures

    func store(_ image: PixelImage) throws -> StoredPicture
    {
        let place = Place(offset: end, length: image.width * image.height * 4)
        try Self.transfer(place) { pwrite(descriptor, image.pixels.contents() + $0, $1, $2) }
        end += place.length
        return StoredPicture(pixels: .file(self, place), width: image.width, height: image.height)
    }

    /// Begins to read pictures that are needed soon, and forgets others that were read ahead.
    func readAhead(_ pictures: [TargetPixels])
    {
        var next: [Place: Reading] = [:]
        for case .file(let file, let place) in pictures where file === self
        {
            next[place] = ahead[place] ?? next[place] ?? Reading(on: queue) { try self.load(place) }
        }
        ahead = next
    }

    func read(_ place: Place) throws -> MTLBuffer
    {
        try ahead.removeValue(forKey: place)?.finish() ?? load(place)
    }

    private func load(_ place: Place) throws -> MTLBuffer
    {
        guard let buffer = device.makeBuffer(length: place.length, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the photos")
        }
        try Self.transfer(place) { pread(descriptor, buffer.contents() + $0, $1, $2) }
        return buffer
    }

    /// Calls `body` with how far it is, how many bytes are left and where in the file they go, until all are done.
    private static func transfer(_ place: Place, _ body: (Int, Int, off_t) -> Int) throws
    {
        var done = 0
        while done < place.length
        {
            let count = body(done, place.length - done, off_t(place.offset + done))
            if count < 0, errno == EINTR
            {
                continue
            }
            guard count > 0 else
            {
                throw failure("used")
            }
            done += count
        }
    }

    private static func failure(_ what: String) -> GossamerError
    {
        .scene("the temporary file for the photos can't be \(what): \(String(cString: strerror(errno)))")
    }
}
