#pragma once
#include <cmath>
#include <algorithm>
#include <iostream> 
#include <iomanip>

#include "dim3.h"
#include "timelayer.h"

const double PI = std::acos(-1.0);

double parse(const std::string& s) {
    if (s == "pi") return PI;
    return std::stod(s);
}

class Environment {

    public:
        int N, K;
        double Lx, Ly, Lz, at, hx, hy, hz, tau, T;

        std::vector<double> sinx, siny, sinz, cost;

        Environment(double Lx, double Ly, double Lz, int N, int K, bool quiet = true) {
            this -> Lx = Lx;
            this -> Ly = Ly;
            this -> Lz = Lz;
            this -> N = N;
            this -> K = K;

            at = PI * std::sqrt(1 / Lx / Lx + 1 / Ly / Ly + 1 / Lz / Lz);
            hx = Lx / N;
            hy = Ly / N;
            hz = Lz / N;
            tau = 1 / std::sqrt(1 / hx / hx + 1 / hy / hy + 1 / hz / hz) / 2;
            T = tau * K;

            if (not quiet) {
                print_setup();
            }

            sinx = std::vector<double>(N + 1);
            for(int i = 0; i <= N; ++i) {
                sinx[i] = std::sin(PI / Lx * i * hx);
            }

            siny = std::vector<double>(N + 1);
            for(int j = 0; j <= N; ++j) {
                siny[j] = std::sin(PI / Ly * j * hy);
            }

            sinz = std::vector<double>(N + 1);
            for(int k = 0; k <= N; ++k) {
                sinz[k] = std::sin(PI / Lz * k * hz);
            }

            cost = std::vector<double>(K + 1);
            for(int t = 0; t <= K; ++t) {
                cost[t] = std::cos(at * tau * t);
            }
        }

        double sol_analytical(int i, int j, int k, int t) const {
            return sinx[i] * siny[j] * sinz[k] * cost[t];
        }

        double laplacian(const TimeLayer& layer, int i, int j, int k) const {
            return (layer(i - 1, j, k) - 2 * layer(i, j, k) + layer(i + 1, j, k)) / hx / hx + 
                (layer(i, j - 1, k) - 2 * layer(i, j, k) + layer(i, j + 1, k)) / hy / hy + 
                (layer(i, j, k - 1) - 2 * layer(i, j, k) + layer(i, j, k + 1)) / hz / hz;
        }


        void compute_initial_layer(TimeLayer& layer, const Dim3& blockSize, const Dim3& blockBegin) const {
            #pragma omp parallel for
            for(int i = 0; i <= blockSize.x; ++i)
                for(int j = 0; j <= blockSize.y; ++j)
                    for(int k = 0; k <= blockSize.z; ++k) 
                        layer(i, j, k) = sol_analytical(
                            blockBegin.x + i, blockBegin.y + j, blockBegin.z + k, 0
                        );
        }

        void compute_initial_layer(TimeLayer& layer) const {
            compute_initial_layer(layer, Dim3{N, N, N}, Dim3{0, 0, 0});
        }

        void compute_first_layer(const TimeLayer& u0, TimeLayer& u1, const Dim3& blockSize) const{
            #pragma omp parallel for
            for(int i = 1; i < blockSize.x; ++i)
                for(int j = 1; j < blockSize.y; ++j)
                    for(int k = 1; k < blockSize.z; ++k) {
                        u1(i, j, k) = u0(i, j, k) + tau * tau * laplacian(u0, i, j, k) / 2;
                    }
        }

        void compute_first_layer(const TimeLayer& u0, TimeLayer& u1) const{
            compute_first_layer(u0, u1, Dim3{N, N, N});
        }

        void compute_next_layer(const TimeLayer& prev_layer, const TimeLayer& curr_layer, TimeLayer& next_layer, const Dim3& blockSize) const {
            #pragma omp parallel for
            for(int i = 1; i < blockSize.x; ++i)
                for(int j = 1; j < blockSize.y; ++j)
                    for(int k = 1; k < blockSize.z; ++k) {
                        double lapl = laplacian(curr_layer, i, j, k);
                        double val = 2 * curr_layer(i, j, k) - prev_layer(i, j, k) + tau * tau * lapl;
                        next_layer(i, j, k) = val;
                    }
        }

        void compute_next_layer(const TimeLayer& prev_layer, const TimeLayer& curr_layer, TimeLayer& next_layer) const {
            compute_next_layer(prev_layer, curr_layer, next_layer, Dim3{N, N, N});
        }


        double max_error(const TimeLayer& curr_layer, int t, const Dim3& blockSize, const Dim3& blockBegin) const {
            double max_diff = 0.0;
            #pragma omp parallel for reduction(max:max_diff)
            for(int i = 1; i < blockSize.x; ++i)
                for(int j = 1; j < blockSize.y; ++j)
                    for(int k = 1; k < blockSize.z; ++k) {
                        double diff = sol_analytical(
                            blockBegin.x + i, blockBegin.y + j,
                            blockBegin.z + k, t
                        ) - curr_layer(i, j, k);
                        max_diff = std::max(max_diff, std::abs(diff));
                    }
            return max_diff;
        }

        double max_error(const TimeLayer& curr_layer, int t) const {
            return max_error(curr_layer, t, Dim3{N, N, N}, Dim3{0, 0, 0});
        }

        // ии-генерация
        void print_setup(std::ostream& os = std::cout) const {
            const double courant = tau * std::sqrt(1 / hx / hx + 1 / hy / hy + 1 / hz / hz);

            std::ios_base::fmtflags old_flags = os.flags();
            std::streamsize old_prec = os.precision();

            os << "==================== Setup ====================\n";
            os << std::left;
            os << std::setw(10) << "Lx"      << " = " << std::setprecision(10) << Lx << '\n';
            os << std::setw(10) << "Ly"      << " = " << Ly << '\n';
            os << std::setw(10) << "Lz"      << " = " << Lz << '\n';
            os << std::setw(10) << "N"       << " = " << N  << "  (grid " << N + 1 << "^3 points)\n";
            os << std::setw(10) << "K"       << " = " << K  << '\n';
            os << "-----------------------------------------------\n";
            os << std::scientific << std::setprecision(4);
            os << std::setw(10) << "hx"      << " = " << hx  << '\n';
            os << std::setw(10) << "hy"      << " = " << hy  << '\n';
            os << std::setw(10) << "hz"      << " = " << hz  << '\n';
            os << std::setw(10) << "tau"     << " = " << tau << '\n';
            os << std::setw(10) << "T"       << " = " << T   << '\n';
            os << std::setw(10) << "a_t"     << " = " << at  << '\n';
            os << std::setw(10) << "Courant" << " = " << courant << "  (stable if <= 1)\n";
            os << "===============================================\n";

            os.flags(old_flags);
            os.precision(old_prec);
        }
};

Environment setup_env(int argc, char** argv, bool quiet = false) {
    if (argc < 6) {
        throw std::invalid_argument("usage: ./main Lx Ly Lz N K");
    }

    double Lx = parse(argv[1]);
    double Ly = parse(argv[2]);
    double Lz = parse(argv[3]);
    int N = std::stoi(argv[4]);
    int K = std::stoi(argv[5]);
    Environment env(Lx, Ly, Lz, N, K, quiet);
    return env;
}