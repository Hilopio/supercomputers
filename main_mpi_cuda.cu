#include <algorithm>
#include <iostream>
#include <set>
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

int count_used_gpus(int device_id, int rank, int size) {
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device_id));
    const int length = sizeof(properties.uuid.bytes);
    std::vector<char> ids(rank == 0 ? size * length : 0);
    MPI_Gather(properties.uuid.bytes, length, MPI_BYTE,
               ids.data(), length, MPI_BYTE, 0, MPI_COMM_WORLD);

    std::set<std::string> unique;
    if (rank == 0) {
        for (int i = 0; i < size; ++i) {
            unique.emplace(ids.data() + i * length, length);
        }
    }
    return static_cast<int>(unique.size());
}

int main(int argc, char** argv) {

    const double total_start = wall_time();
    Timings timings;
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

    int inner = env.N - 1;
    if (blockNum.x <= 0 || blockNum.y <= 0 || blockNum.z <= 0 ||
        blockNum.x > inner || blockNum.y > inner || blockNum.z > inner) {
        if (rank == 0) std::cerr << "Each block must have interior points on every axis\n";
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

    double elapsed, max_error, finalize_start;
    const int gpu_count = count_used_gpus(device_id, rank, size);
    dim3 threads(32, 4, 4);
    {
        CudaTimer timer(timings);
        const int nx = blockSize.x + 1;
        const int ny = blockSize.y + 1;
        const int nz = blockSize.z + 1;
        const int faceSize = size == 1 ? 0 : std::max({ny * nz, nx * nz, nx * ny});
        std::vector<double> sendFace(faceSize), recvFace(faceSize);

        const size_t bytes = sizeof(double) * nx * ny * nz;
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
        timings.init = wall_time() - total_start;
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
                timer.begin(timings.next_layer);
                compute_next_layer<<<grid, threads>>>(d_prev, d_curr, d_next, d_env, blockSize);
                CUDA_CHECK(cudaGetLastError());
                timer.end();
                std::swap(d_prev, d_curr);
                std::swap(d_curr, d_next);
            }

            exchange(d_curr, blockSize, blockIdx, blockNum, rank, sendFace.data(), recvFace.data(), timer);

            timer.begin(timings.error);
            compute_max_error<<<grid, threads>>>(d_curr, d_max_error, d_env, blockSize, blockBegin, env.cost[t]);
            CUDA_CHECK(cudaGetLastError());
            timer.end();
        }

        timer.begin(timings.device_to_host);
        CUDA_CHECK(cudaMemcpy(&max_error, d_max_error, sizeof(double), cudaMemcpyDeviceToHost));
        timer.end();
        elapsed = MPI_Wtime() - start;
        timer.collect();

        finalize_start = wall_time();
        CUDA_CHECK(cudaFree(d_prev));
        CUDA_CHECK(cudaFree(d_curr));
        CUDA_CHECK(cudaFree(d_next));

        CUDA_CHECK(cudaFree(d_env.sinx));
        CUDA_CHECK(cudaFree(d_env.siny));
        CUDA_CHECK(cudaFree(d_env.sinz));

        CUDA_CHECK(cudaFree(d_max_error));
    }
    timings.finalize = wall_time() - finalize_start;
    finish_mpi_run(timings, total_start, elapsed, max_error, rank);
    if (rank == 0) {
        const MpiRunInfo mpi{size, blockNum};
        const Dim3 cudaBlock{static_cast<int>(threads.x), static_cast<int>(threads.y),
                             static_cast<int>(threads.z)};
        log_run(env, elapsed, max_error, timings, CudaRunInfo{gpu_count, cudaBlock}, mpi);
    }
    return 0;
}
