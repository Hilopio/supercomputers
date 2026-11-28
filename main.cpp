#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "timelayer.h"
#include "environment.h"
#include "run_log.h"

int main(int argc, char** argv) {

    int threads = 1;
    #ifdef _OPENMP
    threads = omp_get_max_threads();
    #endif

    Environment env = setup_env(argc, argv, true);
    TimeLayer prev_layer(env.N), curr_layer(env.N), next_layer(env.N);

    auto start = std::chrono::steady_clock::now();

    env.compute_initial_layer(prev_layer);
    env.compute_first_layer(prev_layer, curr_layer);

    // std::cout << curr_layer(3, 2, 2) << std::endl;

    
    double layer_error = env.max_error(curr_layer, 1);
    double max_error = std::abs(layer_error);

    for(int t = 2; t <= env.K; ++t) {
        env.compute_next_layer(prev_layer, curr_layer, next_layer);
        std::swap(prev_layer, curr_layer);
        std::swap(curr_layer, next_layer);

        layer_error = env.max_error(curr_layer, t);
        max_error = std::max(max_error, std::abs(layer_error));
    }
    
    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    
    log_run(env, elapsed, max_error, threads);

    return 0;
}