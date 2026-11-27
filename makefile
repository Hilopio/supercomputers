CXX = g++
CXXFLAGS = -std=c++11 -O2 -Wall -Wextra -Wno-unknown-pragmas

HEADERS = timelayer.h environment.h

LX ?= 1
LY ?= 1
LZ ?= 1
N ?= 4
K ?= 20
THREADS ?= 4

.PHONY: run clean all run_omp

all: main main_omp

main: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o main

main_omp: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -fopenmp main.cpp -o main_omp

run: main
	./main $(LX) $(LY) $(LZ) $(N) $(K)

run_omp: main_omp
	OMP_NUM_THREADS=$(THREADS) ./main_omp $(LX) $(LY) $(LZ) $(N) $(K)

clean:
	rm -f main main_omp