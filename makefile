CXX = g++
CXXFLAGS = -std=c++11 -O2 -Wall -Wextra -Wno-unknown-pragmas

NVCC = nvcc
HOST_COMP = mpicc
ARCH = sm_60
CUDA_FLAGS = -std=c++11 -O2 -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX -lstdc++ -lm

HEADERS = timelayer.h environment.h dim3.h run_log.h timings.h

LX ?= 1
LY ?= 1
LZ ?= 1
N ?= 4
K ?= 20

THREADS ?= 4

BX ?= 2
BY ?= 2
BZ ?= 2
NP = $(shell echo $$(( $(BX) * $(BY) * $(BZ) )))

.PHONY: run clean all run_omp run_mpi run_mpi_omp run_mpi_cuda

all: main main_omp

main: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o main

main_omp: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -fopenmp main.cpp -o main_omp

main_mpi: main_mpi.cpp mpi_functions.h mpi_timings.h $(HEADERS)
	mpic++ $(CXXFLAGS) main_mpi.cpp -o main_mpi

main_mpi_omp: main_mpi.cpp mpi_functions.h mpi_timings.h $(HEADERS)
	mpic++ $(CXXFLAGS) -fopenmp main_mpi.cpp -o main_mpi_omp

main_mpi_cuda: main_mpi_cuda.cu cuda_functions.cuh cuda_exchange.cuh cuda_timings.cuh mpi_timings.h $(HEADERS)
	$(NVCC) main_mpi_cuda.cu -o main_mpi_cuda $(CUDA_FLAGS)

run: main
	./main $(LX) $(LY) $(LZ) $(N) $(K)

run_omp: main_omp
	OMP_NUM_THREADS=$(THREADS) ./main_omp $(LX) $(LY) $(LZ) $(N) $(K)

run_mpi: main_mpi
	mpirun -np $(NP) ./main_mpi $(LX) $(LY) $(LZ) $(N) $(K) $(BX) $(BY) $(BZ)

run_mpi_omp: main_mpi_omp
	OMP_NUM_THREADS=$(THREADS) mpirun --bind-to none -np $(NP) ./main_mpi_omp $(LX) $(LY) $(LZ) $(N) $(K) $(BX) $(BY) $(BZ)

run_mpi_cuda: main_mpi_cuda
	mpirun -np $(NP) ./main_mpi_cuda $(LX) $(LY) $(LZ) $(N) $(K) $(BX) $(BY) $(BZ)

clean:
	rm -f main main_omp main_mpi main_mpi_omp main_mpi_cuda