#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include "timings.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "timelayer.h"
#include "environment.h"
#include "run_log.h"

int main(int argc, char** argv) {

    const double total_start = wall_time();
    Timings timings;
    int threads = 1;
    #ifdef _OPENMP
    threads = omp_get_max_threads();
    #endif

    Environment env = setup_env(argc, argv, true);
    TimeLayer prev_layer(env.N), curr_layer(env.N), next_layer(env.N);
    const double compute_start = wall_time();
    timings.init = compute_start - total_start;

    Timer timer;
    env.compute_initial_layer(prev_layer);
    timings.initial_layer = timer.lap();
    env.compute_first_layer(prev_layer, curr_layer);
    timings.first_layer = timer.lap();
    double max_error = env.max_error(curr_layer, 1);
    timings.error = timer.lap();

    for (int t = 2; t <= env.K; ++t) {
        Timer step;
        env.compute_next_layer(prev_layer, curr_layer, next_layer);
        timings.next_layer += step.lap();
        std::swap(prev_layer, curr_layer);
        std::swap(curr_layer, next_layer);

        Timer error_timer;
        const double layer_error = env.max_error(curr_layer, t);
        timings.error += error_timer.lap();
        max_error = std::max(max_error, layer_error);
    }

    const double end = wall_time();
    const double elapsed = end - compute_start;
    timings.total = end - total_start;
    log_run(env, elapsed, max_error, timings, threads);
    return 0;
}
