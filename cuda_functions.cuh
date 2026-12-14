#pragma once

#include <cuda_runtime.h>
#include <mpi.h>
#include <iostream>

#include "dim3.h"


#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << __FILE__ << ":" << __LINE__ << " " << cudaGetErrorString(err) << std::endl; \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

struct DeviceEnvironment {
    double hx, hy, hz, tau;
    double *sinx, *siny, *sinz;

    __device__ double sol_analytical(int i, int j, int k, double cost) const {
        return sinx[i] * siny[j] * sinz[k] * cost;
    }

    __device__ double laplacian(const double* layer, int idx, Dim3 size) const {
        int dx = (size.y + 1) * (size.z + 1);
        int dy = size.z + 1;
        int dz = 1;

        return (layer[idx - dx] - 2 * layer[idx] + layer[idx + dx]) / hx / hx + 
               (layer[idx - dy] - 2 * layer[idx] + layer[idx + dy]) / hy / hy + 
               (layer[idx - dz] - 2 * layer[idx] + layer[idx + dz]) / hz / hz;
    }
};

__device__ int flat_idx(int i, int j, int k, Dim3 size) {
    return (i * (size.y + 1) + j) * (size.z + 1) + k;
}

__global__ void compute_initial_layer(
    double* layer, DeviceEnvironment d_env,
    Dim3 blockSize, Dim3 blockBegin
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;

    if (i > blockSize.x || j > blockSize.y || k > blockSize.z)
        return;

    int idx = flat_idx(i, j, k, blockSize);
    layer[idx] = d_env.sol_analytical(
        blockBegin.x + i,
        blockBegin.y + j,
        blockBegin.z + k,
        1.0
    );
}

__global__ void compute_first_layer(
    const double* prev, double* curr,
    DeviceEnvironment d_env, Dim3 blockSize
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;

    if (i == 0 || i >= blockSize.x ||
        j == 0 || j >= blockSize.y ||
        k == 0 || k >= blockSize.z)
        return;

    int idx = flat_idx(i, j, k, blockSize);
    double lapl = d_env.laplacian(prev, idx, blockSize);
    curr[idx] = prev[idx] + d_env.tau * d_env.tau * lapl / 2;
}

__global__ void compute_next_layer(
    const double* prev, const double* curr, double* next,
    DeviceEnvironment d_env, Dim3 blockSize
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;

    if (i == 0 || i >= blockSize.x ||
        j == 0 || j >= blockSize.y ||
        k == 0 || k >= blockSize.z)
        return;

    int idx = flat_idx(i, j, k, blockSize);
    double lapl = d_env.laplacian(curr, idx, blockSize);
    next[idx] = 2 * curr[idx] - prev[idx] + d_env.tau * d_env.tau * lapl;
}

__device__ double warp_max(double value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        double other = __shfl_down_sync(0xffffffff, value, offset);
        value = fmax(value, other);
    }
    return value;
}

__device__ void atomic_max_double(double* addr, double value) {
    atomicMax(
        reinterpret_cast<unsigned long long*>(addr),
        static_cast<unsigned long long>(__double_as_longlong(value))
    );
}

__global__ void compute_max_error(
    const double* curr, double* max_error, DeviceEnvironment d_env,
    Dim3 blockSize, Dim3 blockBegin, double cos_t
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;

    double diff = 0.0;

    if (i > 0 && i < blockSize.x && j > 0 && j < blockSize.y && k > 0 && k < blockSize.z) {
        
        double gt = d_env.sol_analytical(
            blockBegin.x + i,
            blockBegin.y + j,
            blockBegin.z + k,
            cos_t
        );
    
        int idx = flat_idx(i, j, k, blockSize);
        diff = fabs(gt - curr[idx]);
    }

    double warp_error = warp_max(diff);
    if (threadIdx.x == 0) {
        atomic_max_double(max_error, warp_error);
    }
}

void check_setup(int argc, char** argv, int size, int device_count) {

    if (device_count == 0) {
        std::cerr << "No CUDA devices found" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (argc != 9) {
        std::cerr << "Invalid number of arguments" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int inner = std::stoi(argv[4]) - 1;
    int x = std::stoi(argv[6]);
    int y = std::stoi(argv[7]);
    int z = std::stoi(argv[8]);

    if (x <= 0 || y <= 0 || z <= 0 || x > inner || y > inner || z > inner) {
        std::cerr << "Invalid block dimensions" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (size != x * y * z) {
        std::cerr << "Number of MPI processes must equal BX * BY * BZ" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void setup_region(
    char** argv, int rank,
    Dim3& blockNum, Dim3& blockIdx, Dim3& blockSize, Dim3& blockBegin
) {

    blockNum = {
        std::stoi(argv[6]),
        std::stoi(argv[7]),
        std::stoi(argv[8])
    };

    blockIdx = {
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
    const int inner = std::stoi(argv[4]) - 1;

    blockSize = {
        inner / blockNum.x + (blockIdx.x < inner % blockNum.x) + 1,
        inner / blockNum.y + (blockIdx.y < inner % blockNum.y) + 1,
        inner / blockNum.z + (blockIdx.z < inner % blockNum.z) + 1,
    };

    blockBegin = {
        blockIdx.x * (inner / blockNum.x) + std::min(blockIdx.x, inner % blockNum.x),
        blockIdx.y * (inner / blockNum.y) + std::min(blockIdx.y, inner % blockNum.y),
        blockIdx.z * (inner / blockNum.z) + std::min(blockIdx.z, inner % blockNum.z),
    };
}
