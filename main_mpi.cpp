#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include "mpi_timings.h"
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

    const double total_start = wall_time();
    Timings timings;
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

    timings.init = wall_time() - total_start;
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    Timer timer;
    env.compute_initial_layer(prev_partlayer, blockSize, blockBegin);
    timings.initial_layer = timer.lap();
    env.compute_first_layer(prev_partlayer, curr_partlayer, blockSize);
    timings.first_layer = timer.lap();

    double max_error = 0;
    for (int t = 1; t <= env.K; ++t) {
        if (t > 1) {
            Timer step;
            env.compute_next_layer(prev_partlayer, curr_partlayer, next_partlayer, blockSize);
            timings.next_layer += step.lap();
            std::swap(prev_partlayer, curr_partlayer);
            std::swap(curr_partlayer, next_partlayer);
        }

        exchange(curr_partlayer, blockSize, blockIdx, blockNum, timings);
        Timer error_timer;
        const double layer_error = env.max_error(curr_partlayer, t, blockSize, blockBegin);
        timings.error += error_timer.lap();
        max_error = std::max(max_error, layer_error);
    }

    double elapsed = MPI_Wtime() - start;
    finish_mpi_run(timings, total_start, elapsed, max_error, rank);
    if (rank == 0) {
        int threads = 1;
        #ifdef _OPENMP
        threads = omp_get_max_threads();
        #endif

        const MpiRunInfo mpi{size, blockNum};
        log_run(env, elapsed, max_error, timings, threads, &mpi);
    }
    return 0;
}
