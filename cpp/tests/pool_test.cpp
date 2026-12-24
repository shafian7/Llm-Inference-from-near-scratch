// Stress test for the thread pool:  pool_test <rounds>
// Meant to be run under ThreadSanitizer, with few rounds because that is slow.
#include "thread_pool.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const int rounds = argc == 2 ? std::atoi(argv[1]) : 3000;
    for (const int threads : {1, 2, 4, 7}) {
        ThreadPool pool(threads);
        if (pool.size() != threads) return 1;
        // Plain ints on purpose: if two threads got the same task, or run() returned
        // early, that would be a data race, which ThreadSanitizer reports.
        std::vector<int> hits(100);
        int expected_total = 0;
        for (int round = 0; round < rounds; ++round) {
            const std::size_t tasks = static_cast<std::size_t>(round) % (hits.size() + 1);
            pool.run(tasks, [&hits](std::size_t i) { ++hits[i]; });
            expected_total += static_cast<int>(tasks);
            // Now and then pause for long enough that the workers fall asleep.
            if (round % 50 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        int total = 0;
        for (const int h : hits) total += h;
        if (total != expected_total) {
            std::printf("%d threads: %d calls, expected %d\n", threads, total, expected_total);
            return 1;
        }
    }
    // Pools that are destroyed while their workers are busy starting up or asleep.
    for (int i = 0; i < 50; ++i) {
        ThreadPool pool(4);
        if (i % 10 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    std::puts("ok");
    return 0;
}
