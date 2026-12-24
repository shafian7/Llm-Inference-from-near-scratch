// A fork-join thread pool for very short parallel sections.
//
// One decoded token runs a couple of hundred parallel sections of some tens of
// microseconds each. Waking a sleeping thread costs about as much as such a section, so
// idle workers spin briefly before going to sleep.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

class ThreadPool {
public:
    // Uses `threads` threads in total, counting the caller. 0 picks a good number for this machine.
    explicit ThreadPool(int threads = 0);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls f(0) ... f(tasks - 1), spread over the threads, and returns when all are done.
    // f must not throw or call run(). Only one thread at a time may call run().
    template <class F>
    void run(std::size_t tasks, const F& f) {
        if (workers_.empty() || tasks <= 1) {
            for (std::size_t i = 0; i < tasks; ++i) f(i);
            return;
        }
        dispatch(tasks, [](const void* ctx, std::size_t i) { (*static_cast<const F*>(ctx))(i); }, &f);
    }

private:
    using Call = void (*)(const void* ctx, std::size_t task);

    void dispatch(std::size_t tasks, Call call, const void* ctx);
    void claim_tasks() noexcept;
    void worker() noexcept;

    // The current job. Written by run() only while every worker is idle.
    Call call_ = nullptr;
    const void* ctx_ = nullptr;
    std::size_t tasks_ = 0;

    std::atomic<std::size_t> next_{0};     // next task to hand out
    std::atomic<int> busy_{0};             // workers that haven't finished the current job
    std::atomic<std::uint32_t> epoch_{0};  // goes up by one per job, which is what starts it
    std::atomic<bool> stop_{false};

    std::atomic<int> sleepers_{0};
    std::mutex mutex_;
    std::condition_variable wake_;
    std::vector<std::thread> workers_;
};
