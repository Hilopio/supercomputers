#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <mpi.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dim3.h"
#include "timelayer.h"
#include "environment.h"
#include "mpi_functions.h"
#include "run_log.h"


int main(int argc, char** argv) {

    #ifdef _OPENMP
        const int required = MPI_THREAD_FUNNELED;
    #else
        const int required = MPI_THREAD_SINGLE;
    #endif

    int provided;
    MPI_Init_thread(&argc, &argv, required, &provided);
    if (provided < required) {
        std::cerr << "MPI thread support is insufficient\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // MPI_Init(&argc, &argv);

    int size, rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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


    TimeLayer prev_partlayer(blockSize.x, blockSize.y, blockSize.z),
              curr_partlayer(blockSize.x, blockSize.y, blockSize.z),
              next_partlayer(blockSize.x, blockSize.y, blockSize.z);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    env.compute_initial_layer(prev_partlayer, blockSize, blockBegin);
    env.compute_first_layer(prev_partlayer, curr_partlayer, blockSize);
    exchange(curr_partlayer, blockSize, blockIdx, blockNum);

    double layer_error = env.max_error(curr_partlayer, 1, blockSize, blockBegin);
    double max_error = std::abs(layer_error);

    for (int t = 2; t <= env.K; ++t) {
        env.compute_next_layer(prev_partlayer, curr_partlayer, next_partlayer, blockSize);

        std::swap(prev_partlayer, curr_partlayer);
        std::swap(curr_partlayer, next_partlayer);

        exchange(curr_partlayer, blockSize, blockIdx, blockNum);

        layer_error = env.max_error(curr_partlayer, t, blockSize, blockBegin);
        max_error = std::max(max_error, std::abs(layer_error));
    }

    const double elapsed = MPI_Wtime() - start;
    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double global_max_error = 0.0;
    MPI_Reduce(&max_error, &global_max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {

        int threads = 1;
        #ifdef _OPENMP
        threads = omp_get_max_threads();
        #endif

        const MpiRunInfo mpi{size, blockNum};
        log_run(env, max_elapsed, global_max_error, threads, &mpi);
    }

    MPI_Finalize();
    return 0;
}