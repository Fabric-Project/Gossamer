import Darwin
import Foundation
import Synchronization

/// Measures how much more memory this process takes than when it began to watch, on a thread of its own. Tests that run at the same time count as well.
final class MemoryWatch: Sendable
{
    private let start = MemoryWatch.footprint()
    private let most = Mutex(0)
    private let isDone = Atomic(false)
    private let ended = DispatchSemaphore(value: 0)

    init()
    {
        Thread.detachNewThread { [self] in
            while !isDone.load(ordering: .relaxed)
            {
                let now = Self.footprint() - start
                most.withLock { $0 = max($0, now) }
                usleep(500)
            }
            ended.signal()
        }
    }

    /// Bytes taken at this moment
    var now: Int { Self.footprint() - start }

    /// The most bytes taken
    func finish() -> Int
    {
        isDone.store(true, ordering: .relaxed)
        ended.wait()
        return most.withLock { $0 }
    }

    /// What Activity Monitor calls memory
    private static func footprint() -> Int
    {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? Int(info.phys_footprint) : 0
    }
}
