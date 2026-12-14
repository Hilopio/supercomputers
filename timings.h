#pragma once

#include <chrono>

inline double wall_time() {
    using namespace std::chrono;
    return duration<double>(
        steady_clock::now().time_since_epoch()
    ).count();
}

struct Timings {
    const double total_start = wall_time();
    double total = 0;
    double init = 0;
    double initial_layer = 0;
    double first_layer = 0;
    double next_layer = 0;
    double error = 0;
    double host_to_device = 0;
    double device_to_host = 0;
    double exchange = 0;
    double pack = 0;
    double unpack = 0;
    double reduce = 0;
    double finalize = 0;
};

class Timer {
    double start = wall_time();

public:
    double lap() {
        const double now = wall_time();
        const double elapsed = now - start;
        start = now;
        return elapsed;
    }
};
