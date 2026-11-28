#pragma once
#include <vector>

class TimeLayer {
    int Nx, Ny, Nz;
    std::vector<double> layer;

    int flat_idx(int i, int j, int k) const {
        return ((Ny + 1) * i + j) * (Nz + 1) + k;
    }

    public:
        TimeLayer(int nx, int ny, int nz){
            Nx = nx;
            Ny = ny;
            Nz = nz;
            layer = std::vector<double>((Nx + 1) * (Ny + 1) * (Nz + 1));
        }

        TimeLayer(int n) : TimeLayer(n, n, n) {}

        double operator()(int i, int j, int k) const {
            return layer[flat_idx(i, j, k)];
        }

        double& operator()(int i, int j, int k) {
            return layer[flat_idx(i, j, k)];
        }
};
