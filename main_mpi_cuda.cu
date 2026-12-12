#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <mpi.h>
#include <cuda_runtime.h>

#include "dim3.h"
#include "timelayer.h"
#include "environment.h"
#include "mpi_functions.h"
#include "run_log.h"
#include "cuda_functions.cuh"


int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cerr << "No CUDA devices found" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int device_id = rank % device_count;
    CUDA_CHECK(cudaSetDevice(device_id));

    Environment env = setup_env(argc, argv, true);

    if (argc != 9) {
        std::cerr << "Error! Not enough arguments!" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const Dim3 blockNum{std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8])};

    if (size != blockNum.x * blockNum.y * blockNum.z) {
        std::cerr << "ERROR: n_proc must be = blockNum.x * blockNum.y * blockNum.z but blockNum.x = "
        << blockNum.x << ", blockNum.y = " << blockNum.y << ", blockNum.z = " << blockNum.z
        << " while n_proc = " << size << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const Dim3 blockIdx{
        rank / (blockNum.y * blockNum.z),
        rank / blockNum.z % blockNum.y,
        rank % blockNum.z
    };

    // всего точек N + 1 это 2 граничные и (N - 1) inner
    // в каждом блоке local_inner + 2 точки
    // local_inner = inner / blockNum + [idx < inner % blockNum]
    // blockSize = local_inner + 1 --- количество промежутков в блоке
    // т е
    // blockSize = (N - 1) / blockNum + [idx < inner % blockNum] + 1

    int inner = env.N - 1;
    const Dim3 blockSize{
        inner / blockNum.x + (blockIdx.x < inner % blockNum.x ? 1 : 0) + 1,
        inner / blockNum.y + (blockIdx.y < inner % blockNum.y ? 1 : 0) + 1,
        inner / blockNum.z + (blockIdx.z < inner % blockNum.z ? 1 : 0) + 1,
    };

    const Dim3 blockBegin{
        blockIdx.x * (inner / blockNum.x) + std::min(blockIdx.x, inner % blockNum.x),
        blockIdx.y * (inner / blockNum.y) + std::min(blockIdx.y, inner % blockNum.y),
        blockIdx.z * (inner / blockNum.z) + std::min(blockIdx.z, inner % blockNum.z),
    };

    const size_t bytes = sizeof(double) * (blockSize.x + 1) * (blockSize.y + 1) * (blockSize.z + 1);
    double *d_prev, *d_curr, *d_next;
    CUDA_CHECK(cudaMalloc(&d_prev, bytes));
    CUDA_CHECK(cudaMalloc(&d_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_next, bytes));

    CUDA_CHECK(cudaMemset(d_prev, 0, bytes));
    CUDA_CHECK(cudaMemset(d_curr, 0, bytes));
    CUDA_CHECK(cudaMemset(d_next, 0, bytes));

    DeviceEnvironment d_env{env.hx, env.hy, env.hz, env.tau};

    const size_t sin_bytes = sizeof(double) * (env.N + 1);
    CUDA_CHECK(cudaMalloc(&d_env.sinx, sin_bytes));
    CUDA_CHECK(cudaMalloc(&d_env.siny, sin_bytes));
    CUDA_CHECK(cudaMalloc(&d_env.sinz, sin_bytes));

    CUDA_CHECK(cudaMemcpy(d_env.sinx, env.sinx.data(), sin_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_env.siny, env.siny.data(), sin_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_env.sinz, env.sinz.data(), sin_bytes, cudaMemcpyHostToDevice));

    dim3 threads(32, 4, 4);
    dim3 grid(
        (blockSize.z + threads.x) / threads.x,
        (blockSize.y + threads.y) / threads.y,
        (blockSize.x + threads.z) / threads.z
    );

    double* d_max_error;
    CUDA_CHECK(cudaMalloc(&d_max_error, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_max_error, 0, sizeof(double)));

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    compute_initial_layer<<<grid, threads>>>(d_prev, d_env, blockSize, blockBegin);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    compute_first_layer<<<grid, threads>>>(d_prev, d_curr, d_env, blockSize);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // exchange(curr_partlayer, blockSize, blockIdx, blockNum);

    compute_max_error<<<grid, threads>>>(d_curr, d_max_error, d_env, blockSize, blockBegin, env.cost[1]);
    CUDA_CHECK(cudaGetLastError());

    for (int t = 2; t <= env.K; ++t) {
        compute_next_layer<<<grid, threads>>>(d_prev, d_curr, d_next, d_env, blockSize);
        CUDA_CHECK(cudaGetLastError());

        std::swap(d_prev, d_curr);
        std::swap(d_curr, d_next);

        // exchange(curr_partlayer, blockSize, blockIdx, blockNum);

        compute_max_error<<<grid, threads>>>(d_curr, d_max_error, d_env, blockSize, blockBegin, env.cost[t]);
        CUDA_CHECK(cudaGetLastError());
    }

    double max_error;
    CUDA_CHECK(cudaMemcpy(&max_error, d_max_error, sizeof(double), cudaMemcpyDeviceToHost));

    const double elapsed = MPI_Wtime() - start;
    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double global_max_error = 0.0;
    MPI_Reduce(&max_error, &global_max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const MpiRunInfo mpi{size, blockNum};
        log_run(env, max_elapsed, global_max_error, 1, &mpi);
    }

    CUDA_CHECK(cudaFree(d_prev));
    CUDA_CHECK(cudaFree(d_curr));
    CUDA_CHECK(cudaFree(d_next));

    CUDA_CHECK(cudaFree(d_env.sinx));
    CUDA_CHECK(cudaFree(d_env.siny));
    CUDA_CHECK(cudaFree(d_env.sinz));

    CUDA_CHECK(cudaFree(d_max_error));

    MPI_Finalize();
    return 0;
}