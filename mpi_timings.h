#pragma once

#include <mpi.h>
#include "timings.h"

inline void finish_mpi_run(
    Timings& timings, double& elapsed,
    double& max_error, int rank
) {
    double results[] = {elapsed, max_error};
    double maxima[2];
    Timer reduction;
    MPI_Reduce(results, maxima, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    timings.reduce = reduction.lap();

    double* fields[] = {
        &timings.init, &timings.initial_layer, &timings.first_layer,
        &timings.next_layer, &timings.error, &timings.host_to_device,
        &timings.device_to_host, &timings.exchange, &timings.pack,
        &timings.unpack, &timings.reduce, &timings.finalize
    };

    const int count = sizeof(fields) / sizeof(fields[0]);
    double local[count], global[count];
    for (int i = 0; i < count; ++i) {
        local[i] = *fields[i];
    }
    MPI_Reduce(local, global, count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    const double finalize_start = wall_time();
    MPI_Finalize();
    const double end = wall_time();

    if (rank == 0) {
        elapsed = maxima[0];
        max_error = maxima[1];
        for (int i = 0; i < count; ++i) {
            *fields[i] = global[i];
        }
        timings.finalize += end - finalize_start;
        timings.total = end - timings.total_start;
    }
}
