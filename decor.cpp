// build_decoder_classic.cpp
// Классический декодер для MURA/URA по правилу Fenimore-Cannon
#include <iostream>
#include <fstream>
#include <vector>
#include <complex>
#include <cmath>
#include <string>
#include <algorithm>

const int SIZE = 256;

using Complex = std::complex<double>;

// === FFT ===
void fft1d(std::vector<Complex>& a, bool invert) {
    int n = a.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * M_PI / len * (invert ? -1 : 1);
        Complex wlen(cos(ang), sin(ang));
        for (int i = 0; i < n; i += len) {
            Complex w(1);
            for (int j = 0; j < len / 2; ++j) {
                Complex u = a[i + j];
                Complex v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (invert) for (Complex& x : a) x /= n;
}

void fft2d(std::vector<std::vector<Complex>>& a, bool invert) {
    int n = a.size();
    for (int i = 0; i < n; ++i) {
        std::vector<Complex> row(n);
        for (int j = 0; j < n; ++j) row[j] = a[i][j];
        fft1d(row, invert);
        for (int j = 0; j < n; ++j) a[i][j] = row[j];
    }
    for (int j = 0; j < n; ++j) {
        std::vector<Complex> col(n);
        for (int i = 0; i < n; ++i) col[i] = a[i][j];
        fft1d(col, invert);
        for (int i = 0; i < n; ++i) a[i][j] = col[i];
    }
}

void fftshift(std::vector<std::vector<double>>& data) {
    int n = data.size();
    int half = n / 2;
    std::vector<std::vector<double>> shifted(n, std::vector<double>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            shifted[(i + half) % n][(j + half) % n] = data[i][j];
    data = shifted;
}

void save_pgm(const std::vector<std::vector<double>>& data, const std::string& filename) {
    double min_val = data[0][0], max_val = data[0][0];
    for (const auto& row : data)
        for (double v : row) {
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
        }
    
    std::ofstream f(filename);
    f << "P2\n" << SIZE << " " << SIZE << "\n255\n";
    for (int i = 0; i < SIZE; ++i) {
        for (int j = 0; j < SIZE; ++j) {
            int gray = 0;
            if (max_val > min_val) {
                double normalized = (data[i][j] - min_val) / (max_val - min_val);
                gray = static_cast<int>(std::round(255.0 * normalized));
            }
            f << gray << (j < SIZE - 1 ? " " : "\n");
        }
    }
    f.close();
}

int main() {
    std::cout << "=== Classical MURA Decoder (Fenimore-Cannon) ===\n\n";
    
    // 1. Загрузка тенеграммы от точечного источника
    std::string h_path = "./center.txt";
    std::ifstream h_file(h_path);
    if (!h_file.is_open()) {
        std::cerr << "Error: cannot open " << h_path << "\n";
        return 1;
    }
    
    std::vector<std::vector<int>> H_raw(SIZE, std::vector<int>(SIZE, 0));
    int min_h = 1000000, max_h = 0;
    long long sum_h = 0;
    
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            h_file >> H_raw[i][j];
            sum_h += H_raw[i][j];
            if (H_raw[i][j] < min_h) min_h = H_raw[i][j];
            if (H_raw[i][j] > max_h) max_h = H_raw[i][j];
        }
    h_file.close();
    
    std::cout << "Loaded H from: " << h_path << "\n";
    std::cout << "  Range: [" << min_h << ", " << max_h << "]\n";
    std::cout << "  Sum: " << sum_h << "\n\n";
    
    // 2. Бинаризация тенеграммы
    // Threshold: середина между min и max
    int threshold = (min_h + max_h) / 2;
    std::cout << "Binarizing H with threshold = " << threshold << "\n";
    
    std::vector<std::vector<int>> H_bin(SIZE, std::vector<int>(SIZE, 0));
    int count_open = 0;
    
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            if (H_raw[i][j] > threshold) {
                H_bin[i][j] = 1;
                count_open++;
            } else {
                H_bin[i][j] = 0;
            }
        }
    
    double rho = static_cast<double>(count_open) / (SIZE * SIZE);
    std::cout << "  Open pixels: " << count_open << " / " << (SIZE*SIZE) << "\n";
    std::cout << "  Open fraction ρ = " << rho << "\n";
    std::cout << "  Expected ρ for MURA ≈ 0.5\n\n";
    
    // 3. Построение классического декодера по правилу Fenimore-Cannon
    // G[i,j] = 1            если H[i,j] = 1
    // G[i,j] = -ρ/(1-ρ)     если H[i,j] = 0
    double g_zero = -rho / (1.0 - rho);
    std::cout << "Building decoder G:\n";
    std::cout << "  G = 1        for open elements\n";
    std::cout << "  G = " << g_zero << " for closed elements\n\n";
    
    std::vector<std::vector<double>> G(SIZE, std::vector<double>(SIZE));
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            G[i][j] = (H_bin[i][j] == 1) ? 1.0 : g_zero;
        }
    
    // 4. Проверка: циклическая автокорреляция H_bin ⊛ G
    std::cout << "Computing cyclic cross-correlation H ⊛ G...\n";
    
    std::vector<std::vector<Complex>> H_c(SIZE, std::vector<Complex>(SIZE));
    std::vector<std::vector<Complex>> G_c(SIZE, std::vector<Complex>(SIZE));
    
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            H_c[i][j] = Complex(H_bin[i][j], 0);
            G_c[i][j] = Complex(G[i][j], 0);
        }
    
    // FFT
    fft2d(H_c, false);
    fft2d(G_c, false);
    
    // Cross-correlation в Фурье: conj(H) * G
    std::vector<std::vector<Complex>> R_c(SIZE, std::vector<Complex>(SIZE));
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j)
            R_c[i][j] = std::conj(H_c[i][j]) * G_c[i][j];
    
    // Обратное FFT
    fft2d(R_c, true);
    
    std::vector<std::vector<double>> R(SIZE, std::vector<double>(SIZE));
    double max_r = -1e30, min_r = 1e30;
    int max_i = 0, max_j = 0;
    double sum_r = 0;
    
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            R[i][j] = R_c[i][j].real();
            sum_r += R[i][j];
            if (R[i][j] > max_r) {
                max_r = R[i][j];
                max_i = i;
                max_j = j;
            }
            if (R[i][j] < min_r) min_r = R[i][j];
        }
    
    // fftshift для визуализации
    fftshift(R);
    max_r = R[0][0];
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j)
            if (R[i][j] > max_r) {
                max_r = R[i][j];
                max_i = i;
                max_j = j;
            }
    
    // Контраст: пик / среднее вне пика
    double mean_side = (sum_r - max_r) / (SIZE * SIZE - 1);
    double contrast = max_r / (std::abs(mean_side) + 1e-10);
    
    std::cout << "=== AUTOCORRELATION H ⊛ G ===\n";
    std::cout << "Peak position (after fftshift): (" << max_i << ", " << max_j << ")\n";
    std::cout << "Center: (" << SIZE/2 << ", " << SIZE/2 << ")\n";
    std::cout << "Peak value: " << max_r << "\n";
    std::cout << "Mean of side lobes: " << mean_side << "\n";
    std::cout << "CONTRAST (peak / |side|): " << contrast << "\n";
    std::cout << "Sum: " << sum_r << "\n\n";
    
    // 5. Сохранение декодера
    save_pgm(G, "./decoder_classic.pgm");
    std::cout << "Saved decoder: ./decoder_classic.pgm\n";
    
    std::ofstream g_txt("./decoder_classic.txt");
    g_txt.precision(10);
    for (int i = 0; i < SIZE; ++i) {
        for (int j = 0; j < SIZE; ++j) {
            g_txt << G[i][j];
            if (j < SIZE - 1) g_txt << "\t";
        }
        g_txt << "\n";
    }
    g_txt.close();
    std::cout << "Saved decoder: ./decoder_classic.txt\n";
    
    // Сохранение автокорреляции
    save_pgm(R, "./autocorrelation_H_G.pgm");
    std::cout << "Saved autocorrelation: ./autocorrelation_H_G.pgm\n\n";
    
    // 6. Интерпретация
    std::cout << "=== INTERPRETATION ===\n";
    if (contrast > 100) {
        std::cout << "✓ EXCELLENT! Decoder works perfectly.\n";
        std::cout << "  Contrast > 100 means clean delta-function.\n";
    } else if (contrast > 20) {
        std::cout << "○ OK. Decoder works, but side lobes are visible.\n";
        std::cout << "  Try to adjust threshold for better binarization.\n";
    } else {
        std::cout << "✗ POOR. Decoder does not work.\n";
        std::cout << "  Possible reasons:\n";
        std::cout << "  1. H is not a proper point source tengram\n";
        std::cout << "  2. Threshold is wrong — try manual threshold\n";
        std::cout << "  3. Mask is not MURA-like\n";
    }
    
    std::cout << "\n=== Completed ===\n";
    return 0;
}
