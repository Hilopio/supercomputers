#pragma once

#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "dim3.h"
#include "environment.h"

// ии-генерация
struct MpiRunInfo {
    int ranks;
    Dim3 blocks;
};

inline void log_run(const Environment& env, double elapsed, double max_error,
                    int threads, const MpiRunInfo* mpi = nullptr) {
    const std::time_t now = std::time(nullptr);
    std::ostringstream line;
    char timestamp[64];
    const std::tm* local = std::localtime(&now);
    if (local && std::strftime(timestamp, sizeof timestamp, "%Y-%m-%d %H:%M:%S %z", local)) {
        line << '[' << timestamp << "] ";
    } else {
        line << "[time unavailable] ";
    }

#ifdef _OPENMP
    line << "mode=" << (mpi ? "mpi+omp" : "omp");
#else
    line << "mode=" << (mpi ? "mpi" : "seq");
#endif
    line << " Lx=" << env.Lx << " Ly=" << env.Ly << " Lz=" << env.Lz
         << " N=" << env.N << " K=" << env.K;
    if (mpi) {
        line << " blocks=" << mpi->blocks.x << 'x' << mpi->blocks.y << 'x' << mpi->blocks.z
             << " ranks=" << mpi->ranks << " threads_per_rank=" << threads;
    } else {
        line << " threads=" << threads;
    }
    line << " T=" << env.T << " elapsed_s=" << elapsed << " max_error=" << max_error;

    const std::string message = line.str();
    std::cout << message << '\n';
    std::ofstream log("runs.log", std::ios::app);
    log << message << '\n';
    log.close();
    if (!log) {
        std::cerr << "Could not write to runs.log\n";
    }
}
