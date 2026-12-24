#include "thread_pool.h"

#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#include <algorithm>

namespace {

#ifdef LLM_TSAN
constexpr int kSpins = 100;  // ThreadSanitizer makes every atomic load slow
#else
constexpr int kSpins = 50'000;  // tens of microseconds, longer than the gap between sections
#endif

inline void pause_cpu() {
#ifdef __aarch64__
    __asm__ __volatile__("yield");
#endif
}

int default_threads() {
#ifdef __APPLE__
    // Decoding is limited by how fast weights arrive from memory, and the performance
    // cores alone can't use all of the bandwidth. A few efficiency cores help. Using them
    // all is barely faster on average and much less steady (docs/cpp4-kv-cache.md).
    const auto cores = [](const char* name) {
        int n = 0;
        std::size_t size = sizeof n;
        return sysctlbyname(name, &n, &size, nullptr, 0) == 0 ? n : 0;
    };
    if (const int fast = cores("hw.perflevel0.physicalcpu"); fast > 0)
        return fast + cores("hw.perflevel1.physicalcpu") / 3;
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

}  // namespace

ThreadPool::ThreadPool(int threads) {
    if (threads <= 0) threads = default_threads();
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
    stop_ = true;
    ++epoch_;
    { const std::lock_guard<std::mutex> lock(mutex_); }
    wake_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::claim_tasks() noexcept {
    // Threads take tasks as they become free, so a thread that was interrupted or sits on
    // a slow core just ends up doing fewer.
    while (true) {
        const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= tasks_) return;
        call_(ctx_, i);
    }
}

void ThreadPool::dispatch(std::size_t tasks, Call call, const void* ctx) {
    call_ = call;
    ctx_ = ctx;
    tasks_ = tasks;
    next_.store(0, std::memory_order_relaxed);
    busy_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
    ++epoch_;  // publishes everything written above
    // Either we see the sleeper here, or it sees the new epoch before it sleeps. Taking
    // the lock makes sure it isn't between checking the epoch and starting to wait.
    if (sleepers_ > 0) {
        { const std::lock_guard<std::mutex> lock(mutex_); }
        wake_.notify_all();
    }
    claim_tasks();
    // Wait for the workers, not just for the tasks: afterwards none can still be looking
    // at this job, so the next one can overwrite it.
    while (busy_.load(std::memory_order_acquire) != 0) pause_cpu();
}

void ThreadPool::worker() noexcept {
#ifdef __APPLE__
    // macOS has no way to pin a thread to a core; asking for this class of service is
    // what keeps it on the performance cores.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    std::uint32_t seen = 0;
    while (true) {
        for (int i = 0; i < kSpins && epoch_.load(std::memory_order_acquire) == seen; ++i) pause_cpu();
        if (epoch_ == seen) {
            std::unique_lock<std::mutex> lock(mutex_);
            ++sleepers_;
            wake_.wait(lock, [&] { return epoch_ != seen; });
            --sleepers_;
        }
        if (stop_) return;
        ++seen;
        claim_tasks();
        busy_.fetch_sub(1, std::memory_order_release);
    }
}
