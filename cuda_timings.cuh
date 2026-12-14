#pragma once

#include <cuda_runtime.h>
#include "cuda_functions.cuh"
#include "timings.h"

class CudaTimer {
    struct Interval {
        cudaEvent_t start, stop;
        double* seconds;
    };

    static const int capacity = 128;
    Interval intervals[capacity];
    int used = 0;

public:
    Timings& timings;

    CudaTimer(const CudaTimer&) = delete;
    CudaTimer& operator=(const CudaTimer&) = delete;

    explicit CudaTimer(Timings& timings) : timings(timings) {
        for (auto& interval : intervals) {
            CUDA_CHECK(cudaEventCreate(&interval.start));
            CUDA_CHECK(cudaEventCreate(&interval.stop));
        }
    }

    void begin(double& seconds) {
        if (used == capacity) collect();
        intervals[used].seconds = &seconds;
        CUDA_CHECK(cudaEventRecord(intervals[used].start));
    }

    void end() {
        CUDA_CHECK(cudaEventRecord(intervals[used].stop));
        ++used;
    }

    void collect() {
        if (!used) return;
        CUDA_CHECK(cudaEventSynchronize(intervals[used - 1].stop));
        for (int i = 0; i < used; ++i) {
            const Interval& interval = intervals[i];
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, interval.start, interval.stop));
            *interval.seconds += ms * 0.001;
        }
        used = 0;
    }

    ~CudaTimer() {
        collect();
        for (auto& interval : intervals) {
            CUDA_CHECK(cudaEventDestroy(interval.start));
            CUDA_CHECK(cudaEventDestroy(interval.stop));
        }
    }
};
