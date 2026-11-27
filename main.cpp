#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <fstream>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "timelayer.h"
#include "environment.h"

const std::string LOGFILE = "results.log";

double parse(const std::string& s) {
    if (s == "pi") return PI;
    return std::stod(s);
}

Environment setup_env(int argc, char** argv) {
    if (argc < 6) {
        throw std::invalid_argument("usage: ./main Lx Ly Lz N K");
    }

    double Lx = parse(argv[1]);
    double Ly = parse(argv[2]);
    double Lz = parse(argv[3]);
    int N = std::stoi(argv[4]);
    int K = std::stoi(argv[5]);
    Environment env(Lx, Ly, Lz, N, K);
    return env;
}

int main(int argc, char** argv) {

    int threads = 0;
    #ifdef _OPENMP
    threads = omp_get_max_threads();
    #endif

    Environment env = setup_env(argc, argv);
    TimeLayer prev_layer(env.N), curr_layer(env.N), next_layer(env.N);

    auto start = std::chrono::steady_clock::now();

    env.compute_initial_layer(prev_layer);
    env.compute_first_layer(prev_layer, curr_layer);
    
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
    
    std::cout<<"Till time T = " << env.K * env.tau << "  maximum error = " << max_error 
    << "  elapsed time = " << elapsed << std::endl;
    std::ofstream log(LOGFILE, std::ios::app);
    log << env.Lx << ',' << env.Ly << ',' << env.Lz << ',' << env.N << ','  << env.K << ','
        << threads << ',' << env.T << ',' << elapsed << ',' << max_error << '\n';

    return 0;
}