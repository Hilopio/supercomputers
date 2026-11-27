#pragma once
#include <vector>

class TimeLayer {
    int N;
    std::vector<double> layer;

    int flat_idx(int i, int j, int k) const {
        return (N + 1) * (N + 1) * i + (N + 1) * j + k;
    }

    public:
        TimeLayer(int n) {
            N = n;
            layer = std::vector<double>((N + 1) * (N + 1) * (N + 1));
        }

        double operator()(int i, int j, int k) const {
            return layer[flat_idx(i, j, k)];
        }

        double& operator()(int i, int j, int k) {
            return layer[flat_idx(i, j, k)];
        }
};
