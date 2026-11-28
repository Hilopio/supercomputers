#!/bin/bash
#SBATCH --job-name=mpi_one
#SBATCH --partition=high
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=00:02:00
#SBATCH --output=mpi_one.%j.out
#SBATCH --error=mpi_one.%j.err

# mpirun -np 8 ./main_mpi 1 1 1 128 16 2 2 2
OMP_NUM_THREADS=2 OMP_DYNAMIC=false mpirun -np 8 ./main_mpi_omp 1 1 1 128 16 2 2 2
