// Gossamer is for Apple silicon only, but Xcode compiles packages for Intel too when it archives, and Intel Macs have no Float16.
// This lets that part compile. It never ends up in the app.
#if arch(x86_64)
typealias Float16 = Float

extension Float
{
    init(bitPattern: UInt16)
    {
        fatalError("Gossamer needs Apple silicon")
    }
}
#endif
