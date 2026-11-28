CXX = g++
CXXFLAGS = -std=c++11 -O2 -Wall -Wextra -Wno-unknown-pragmas

HEADERS = timelayer.h environment.h dim3.h run_log.h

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

.PHONY: run clean all run_omp run_mpi run_mpi_omp

all: main main_omp

main: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o main

main_omp: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -fopenmp main.cpp -o main_omp

main_mpi: main_mpi.cpp mpi_functions.h $(HEADERS)
	mpic++ $(CXXFLAGS) main_mpi.cpp -o main_mpi

main_mpi_omp: main_mpi.cpp mpi_functions.h $(HEADERS)
	mpic++ $(CXXFLAGS) -fopenmp main_mpi.cpp -o main_mpi_omp

run: main
	./main $(LX) $(LY) $(LZ) $(N) $(K)

run_omp: main_omp
	OMP_NUM_THREADS=$(THREADS) ./main_omp $(LX) $(LY) $(LZ) $(N) $(K)

run_mpi: main_mpi
	mpirun -np $(NP) ./main_mpi $(LX) $(LY) $(LZ) $(N) $(K) $(BX) $(BY) $(BZ)

run_mpi_omp: main_mpi_omp
	OMP_NUM_THREADS=$(THREADS) mpirun --bind-to none -np $(NP) ./main_mpi_omp $(LX) $(LY) $(LZ) $(N) $(K) $(BX) $(BY) $(BZ)

clean:
	rm -f main main_omp main_mpi main_mpi_omp