#pragma once

#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "dim3.h"
#include "environment.h"
#include "timings.h"

// ии-генерация
struct MpiRunInfo {
    int ranks;
    Dim3 blocks;
};

struct CudaRunInfo {
    int gpus;
    Dim3 block;
};

inline void write_run(const Environment& env, double elapsed, double max_error, const Timings& timings,
                      const char* mode, const MpiRunInfo* mpi, const std::string& resources) {
    const std::time_t now = std::time(nullptr);
    std::ostringstream report;
    report << '\n';
    char timestamp[64];
    const std::tm* local = std::localtime(&now);
    if (local && std::strftime(timestamp, sizeof timestamp, "%Y-%m-%d %H:%M:%S %z", local)) {
        report << '[' << timestamp << "] ";
    } else {
        report << "[time unavailable] ";
    }

    report << mode << '\n';
    report << "N=" << env.N << "  K=" << env.K << "  L=("
           << env.Lx << ", " << env.Ly << ", " << env.Lz << ")  T=" << env.T << '\n';
    if (mpi) {
        report << "ranks=" << mpi->ranks << "  blocks=" << mpi->blocks.x << 'x'
               << mpi->blocks.y << 'x' << mpi->blocks.z << ' ';
    }
    report << resources << '\n'
           << "max_error=" << std::scientific << std::setprecision(6) << max_error << '\n'
           << std::fixed << "total=" << timings.total << " s    elapsed=" << elapsed << " s\n"
           << "------------------------------------\n"
           << "Stage                      Time (ms)\n"
           << "------------------------------------\n";

    const auto row = [&](const char* name, double seconds) {
        report << std::left << std::setw(21) << name << std::right << std::setw(15)
               << std::setprecision(4) << seconds * 1000 << '\n';
    };
    row("Initialization", timings.init);
    row("Initial layer", timings.initial_layer);
    row("First layer", timings.first_layer);
    row("Next layers", timings.next_layer);
    row("Error calculation", timings.error);
    if (timings.host_to_device || timings.device_to_host) {
        row("CPU -> GPU", timings.host_to_device);
        row("GPU -> CPU", timings.device_to_host);
    }
    if (timings.pack || timings.unpack) {
        row("Pack faces", timings.pack);
        row("Unpack faces", timings.unpack);
    }
    if (mpi) {
        row("MPI exchange", timings.exchange);
        row("MPI reduction", timings.reduce);
        row("Finalization", timings.finalize);
    }
    const std::string message = report.str();
    std::cout << message;
    std::ofstream log("runs.log", std::ios::app);
    log << message;
    log.close();
    if (!log) {
        std::cerr << "Could not write to runs.log\n";
    }
}

inline void log_run(const Environment& env, double elapsed, double max_error, const Timings& timings,
                    int threads, const MpiRunInfo* mpi = nullptr) {
#ifdef _OPENMP
    const char* mode = mpi ? "mpi+omp" : "omp";
#else
    const char* mode = mpi ? "mpi" : "seq";
#endif
    const char* field = mpi ? " threads_per_rank=" : " threads=";
    write_run(env, elapsed, max_error, timings, mode, mpi, field + std::to_string(threads));
}

inline void log_run(const Environment& env, double elapsed, double max_error, const Timings& timings,
                    const CudaRunInfo& cuda, const MpiRunInfo& mpi) {
    std::ostringstream resources;
    resources << " gpus=" << cuda.gpus << " cuda_block="
              << cuda.block.x << 'x' << cuda.block.y << 'x' << cuda.block.z;
    write_run(env, elapsed, max_error, timings, "mpi+cuda", &mpi, resources.str());
}
