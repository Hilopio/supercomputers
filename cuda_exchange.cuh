#pragma once

#include <mpi.h>
#include <cuda_runtime.h>

#include "dim3.h"
#include "cuda_timings.cuh"

inline void exchange_face(
    const double* outgoing, double* incoming, int neighbor,
    int width, int height, int pitch,
    double* sendFace, double* recvFace, CudaTimer& timer
) {
    const size_t rowBytes = width * sizeof(double);
    const size_t pitchBytes = pitch * sizeof(double);
    const int count = width * height;

    timer.begin(timer.timings.device_to_host);
    CUDA_CHECK(cudaMemcpy2D(sendFace, rowBytes, outgoing, pitchBytes, rowBytes, height, cudaMemcpyDeviceToHost));
    timer.end();

    Timer communication;
    MPI_Sendrecv(
        sendFace, count, MPI_DOUBLE, neighbor, 0,
        recvFace, count, MPI_DOUBLE, neighbor, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );
    timer.timings.exchange += communication.lap();

    timer.begin(timer.timings.host_to_device);
    CUDA_CHECK(cudaMemcpy2D(incoming, pitchBytes, recvFace, rowBytes, rowBytes, height, cudaMemcpyHostToDevice));
    timer.end();
}

inline void exchange(
    double* layer, Dim3 blockSize, Dim3 blockIdx, Dim3 blockNum,
    int rank, double* sendFace, double* recvFace, CudaTimer& timer
) {
    const int nx = blockSize.x + 1, ny = blockSize.y + 1, nz = blockSize.z + 1;
    const int plane = ny * nz;

    const int stride = blockNum.y * blockNum.z;
    if (blockIdx.x > 0) {
        exchange_face(
            layer + plane, layer,
            rank - stride, plane, 1, plane,
            sendFace, recvFace, timer
        );
    }
    if (blockIdx.x < blockNum.x - 1) {
        exchange_face(
            layer + (blockSize.x - 1) * plane, layer + blockSize.x * plane,
            rank + stride, plane, 1, plane,
            sendFace, recvFace, timer
        );
    }

    if (blockIdx.y > 0) {
        exchange_face(
            layer + nz, layer,
            rank - blockNum.z, nz, nx, plane,
            sendFace, recvFace, timer
        );
    }
    if (blockIdx.y < blockNum.y - 1) {
        exchange_face(
            layer + (blockSize.y - 1) * nz, layer + blockSize.y * nz,
            rank + blockNum.z, nz, nx, plane,
            sendFace, recvFace, timer
        );
    }

    if (blockIdx.z > 0) {
        exchange_face(
            layer + 1, layer,
            rank - 1, 1, nx * ny, nz,
            sendFace, recvFace, timer
        );
    }
    if (blockIdx.z < blockNum.z - 1) {
        exchange_face(
            layer + blockSize.z - 1, layer + blockSize.z,
            rank + 1, 1, nx * ny, nz,
            sendFace, recvFace, timer
        );
    }
}
