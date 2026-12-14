#include <algorithm>
#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include "mpi_timings.h"
#include <mpi.h>
#include <cuda_runtime.h>

#include "dim3.h"
#include "timelayer.h"
#include "environment.h"
#include "cuda_exchange.cuh"
#include "run_log.h"
#include "cuda_functions.cuh"


int main(int argc, char** argv) {

    Timings timings;

    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);


    int device_count, device_used;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    device_used = std::min(size, device_count);

    check_setup(argc, argv, size, device_count);

    CUDA_CHECK(cudaSetDevice(rank % device_count));

    Environment env = setup_env(argc, argv, true);

    Dim3 blockNum, blockIdx, blockSize, blockBegin;
    setup_region(argv, rank, blockNum, blockIdx, blockSize, blockBegin);

    const Dim3 cudaBlock{32, 4, 4};
    const dim3 threads(cudaBlock.x, cudaBlock.y, cudaBlock.z);

    CudaTimer timer(timings);
    const int nx = blockSize.x + 1, ny = blockSize.y + 1, nz = blockSize.z + 1;
    const int faceSize = std::max({ny * nz, nx * nz, nx * ny});
    std::vector<double> sendFace(faceSize), recvFace(faceSize);

    const size_t bytes = sizeof(double) * nx * ny * nz;
    double *d_prev, *d_curr, *d_next;
    CUDA_CHECK(cudaMalloc(&d_prev, bytes));
    CUDA_CHECK(cudaMalloc(&d_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_next, bytes));

    CUDA_CHECK(cudaMemset(d_curr, 0, bytes));
    CUDA_CHECK(cudaMemset(d_next, 0, bytes));

    DeviceEnvironment d_env{env.hx, env.hy, env.hz, env.tau};

    const size_t sin_bytes = sizeof(double) * (env.N + 1);
    CUDA_CHECK(cudaMalloc(&d_env.sinx, sin_bytes));
    CUDA_CHECK(cudaMalloc(&d_env.siny, sin_bytes));
    CUDA_CHECK(cudaMalloc(&d_env.sinz, sin_bytes));

    timer.begin(timings.host_to_device);
    CUDA_CHECK(cudaMemcpy(d_env.sinx, env.sinx.data(), sin_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_env.siny, env.siny.data(), sin_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_env.sinz, env.sinz.data(), sin_bytes, cudaMemcpyHostToDevice));

    timer.end();
    dim3 grid(
        (blockSize.z + threads.x) / threads.x,
        (blockSize.y + threads.y) / threads.y,
        (blockSize.x + threads.z) / threads.z
    );

    double* d_max_error;
    CUDA_CHECK(cudaMalloc(&d_max_error, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_max_error, 0, sizeof(double)));

    CUDA_CHECK(cudaDeviceSynchronize());
    timings.init = wall_time() - timings.total_start;
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    timer.begin(timings.initial_layer);
    compute_initial_layer<<<grid, threads>>>(d_prev, d_env, blockSize, blockBegin);
    CUDA_CHECK(cudaGetLastError());
    timer.end();

    timer.begin(timings.first_layer);
    compute_first_layer<<<grid, threads>>>(d_prev, d_curr, d_env, blockSize);
    CUDA_CHECK(cudaGetLastError());
    timer.end();

    for (int t = 1; t <= env.K; ++t) {
        if (t > 1) {
            exchange(d_curr, blockSize, blockIdx, blockNum, rank, sendFace.data(), recvFace.data(), timer);

            timer.begin(timings.next_layer);
            compute_next_layer<<<grid, threads>>>(d_prev, d_curr, d_next, d_env, blockSize);
            CUDA_CHECK(cudaGetLastError());
            timer.end();

            std::swap(d_prev, d_curr);
            std::swap(d_curr, d_next);
        }

        timer.begin(timings.error);
        compute_max_error<<<grid, threads>>>(d_curr, d_max_error, d_env, blockSize, blockBegin, env.cost[t]);
        CUDA_CHECK(cudaGetLastError());
        timer.end();
    }

    double elapsed, max_error;
    timer.begin(timings.device_to_host);
    CUDA_CHECK(cudaMemcpy(&max_error, d_max_error, sizeof(double), cudaMemcpyDeviceToHost));
    timer.end();
    elapsed = MPI_Wtime() - start;
    timer.collect();

    const double finalize_start = wall_time();
    CUDA_CHECK(cudaFree(d_prev));
    CUDA_CHECK(cudaFree(d_curr));
    CUDA_CHECK(cudaFree(d_next));

    CUDA_CHECK(cudaFree(d_env.sinx));
    CUDA_CHECK(cudaFree(d_env.siny));
    CUDA_CHECK(cudaFree(d_env.sinz));

    CUDA_CHECK(cudaFree(d_max_error));

    timings.finalize = wall_time() - finalize_start;
    finish_mpi_run(timings, elapsed, max_error, rank);
    if (rank == 0) {
        log_run(env, elapsed, max_error, timings, device_used, cudaBlock, size, blockNum);
    }
    return 0;
}
