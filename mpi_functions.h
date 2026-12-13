#include <vector>
#include <mpi.h>

#include "timelayer.h"
#include "timings.h"

void exchange_x(TimeLayer& layer, const Dim3& blockSize, const Dim3& blockIdx, const Dim3& blockNum, Timings& timings){
    const int count = (blockSize.z - 1) * (blockSize.y - 1);
    std::vector<double> sendFace(count), recvFace(count);
    int pos;

    if (blockIdx.x > 0) {
        int left_neigb = ((blockIdx.x - 1) * blockNum.y + blockIdx.y) * blockNum.z + blockIdx.z;

        Timer timer;
        pos = 0;
        for (int j = 1; j < blockSize.y; ++j)
            for (int k = 1; k < blockSize.z; ++k) {
                sendFace[pos++] = layer(1, j, k);
            }

        timings.pack += timer.lap();
        MPI_Sendrecv(
            sendFace.data(), count, MPI_DOUBLE, left_neigb, 0,
            recvFace.data(), count, MPI_DOUBLE, left_neigb, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        timings.exchange += timer.lap();

        pos = 0;
        for (int j = 1; j < blockSize.y; ++j)
            for (int k = 1; k < blockSize.z; ++k) {
                layer(0, j, k) = recvFace[pos++];
            }
        timings.unpack += timer.lap();
    }

    if (blockIdx.x < blockNum.x - 1) {
        int right_neigb = ((blockIdx.x + 1) * blockNum.y + blockIdx.y) * blockNum.z + blockIdx.z;

        Timer timer;
        pos = 0;
        for (int j = 1; j < blockSize.y; ++j)
            for (int k = 1; k < blockSize.z; ++k) {
                sendFace[pos++] = layer(blockSize.x - 1, j, k);
            }

        timings.pack += timer.lap();
        MPI_Sendrecv(
            sendFace.data(), count, MPI_DOUBLE, right_neigb, 0,
            recvFace.data(), count, MPI_DOUBLE, right_neigb, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        timings.exchange += timer.lap();

        pos = 0;
        for (int j = 1; j < blockSize.y; ++j)
            for (int k = 1; k < blockSize.z; ++k) {
                layer(blockSize.x, j, k) = recvFace[pos++];
            }
        timings.unpack += timer.lap();
    }
}

void exchange_y(TimeLayer& layer, const Dim3& blockSize, const Dim3& blockIdx, const Dim3& blockNum, Timings& timings){

    const int count = (blockSize.x - 1) * (blockSize.z - 1);
    std::vector<double> sendFace(count), recvFace(count);
    int pos;

    if (blockIdx.y > 0) {
        int left_neigb = (blockIdx.x * blockNum.y + (blockIdx.y - 1)) * blockNum.z + blockIdx.z;

        Timer timer;
        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int k = 1; k < blockSize.z; ++k) {
                sendFace[pos++] = layer(i, 1, k);
            }

        timings.pack += timer.lap();
        MPI_Sendrecv(
            sendFace.data(), count, MPI_DOUBLE, left_neigb, 0,
            recvFace.data(), count, MPI_DOUBLE, left_neigb, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        timings.exchange += timer.lap();

        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int k = 1; k < blockSize.z; ++k) {
                layer(i, 0, k) = recvFace[pos++];
            }
        timings.unpack += timer.lap();
    }

    if (blockIdx.y < blockNum.y - 1) {
        int right_neigb = (blockIdx.x * blockNum.y + (blockIdx.y + 1)) * blockNum.z + blockIdx.z;

        Timer timer;
        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int k = 1; k < blockSize.z; ++k) {
                sendFace[pos++] = layer(i, blockSize.y - 1, k);
            }

        timings.pack += timer.lap();
        MPI_Sendrecv(
            sendFace.data(), count, MPI_DOUBLE, right_neigb, 0,
            recvFace.data(), count, MPI_DOUBLE, right_neigb, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        timings.exchange += timer.lap();

        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int k = 1; k < blockSize.z; ++k) {
                layer(i, blockSize.y, k) = recvFace[pos++];
            }
        timings.unpack += timer.lap();
    }
}

void exchange_z(TimeLayer& layer, const Dim3& blockSize, const Dim3& blockIdx, const Dim3& blockNum, Timings& timings){
    const int count = (blockSize.x - 1) * (blockSize.y - 1);
    std::vector<double> sendFace(count), recvFace(count);
    int pos;

    if (blockIdx.z > 0) {
        int left_neigb = (blockIdx.x * blockNum.y + blockIdx.y) * blockNum.z + blockIdx.z - 1;

        Timer timer;
        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int j = 1; j < blockSize.y; ++j) {
                sendFace[pos++] = layer(i, j, 1);
            }

        timings.pack += timer.lap();
        MPI_Sendrecv(
            sendFace.data(), count, MPI_DOUBLE, left_neigb, 0,
            recvFace.data(), count, MPI_DOUBLE, left_neigb, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        timings.exchange += timer.lap();

        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int j = 1; j < blockSize.y; ++j) {
                layer(i, j, 0) = recvFace[pos++];
            }
        timings.unpack += timer.lap();
    }

    if (blockIdx.z < blockNum.z - 1) {
        int right_neigb = (blockIdx.x * blockNum.y + blockIdx.y) * blockNum.z + blockIdx.z + 1;

        Timer timer;
        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int j = 1; j < blockSize.y; ++j) {
                sendFace[pos++] = layer(i, j, blockSize.z - 1);
            }

        timings.pack += timer.lap();
        MPI_Sendrecv(
            sendFace.data(), count, MPI_DOUBLE, right_neigb, 0,
            recvFace.data(), count, MPI_DOUBLE, right_neigb, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        timings.exchange += timer.lap();

        pos = 0;
        for (int i = 1; i < blockSize.x; ++i)
            for (int j = 1; j < blockSize.y; ++j) {
                layer(i, j, blockSize.z) = recvFace[pos++];
            }
        timings.unpack += timer.lap();
    }
}

void exchange(TimeLayer& layer, const Dim3& blockSize, const Dim3& blockIdx, const Dim3& blockNum, Timings& timings) {
    exchange_x(layer, blockSize, blockIdx, blockNum, timings);
    exchange_y(layer, blockSize, blockIdx, blockNum, timings);
    exchange_z(layer, blockSize, blockIdx, blockNum, timings);
}