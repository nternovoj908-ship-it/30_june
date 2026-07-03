// reconstruct_classic.cpp
// Реконструкция через классическую свёртку с декодером
#include <iostream>
#include <fstream>
#include <vector>
#include <complex>
#include <cmath>
#include <string>

const int SIZE = 256;

using Complex = std::complex<double>;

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
    std::cout << "=== Classical Reconstruction (Cross-Correlation) ===\n\n";
    
    // 1. Загрузка декодера
    std::ifstream g_file("./decoder_classic.txt");
    if (!g_file.is_open()) {
        std::cerr << "Error: cannot open decoder_classic.txt\n";
        std::cerr << "Run build_decoder_classic first!\n";
        return 1;
    }
    
    std::vector<std::vector<double>> G(SIZE, std::vector<double>(SIZE));
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j)
            g_file >> G[i][j];
    g_file.close();
    std::cout << "Loaded decoder G\n";
    
    // 2. Загрузка экспериментальной тенеграммы
    std::ifstream t_file("../geant_source/runs_far_point_R=0.05/imageN_000000.txt");
    if (!t_file.is_open()) {
        std::cerr << "Error: cannot open experimental_tengram.txt\n";
        return 1;
    }
    
    std::vector<std::vector<double>> T(SIZE, std::vector<double>(SIZE));
    long long sum_t = 0;
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            t_file >> T[i][j];
            sum_t += static_cast<long long>(T[i][j]);
        }
    t_file.close();
    std::cout << "Loaded experimental tengram T, sum = " << sum_t << "\n\n";
    
    // 3. FFT обоих
    std::vector<std::vector<Complex>> G_c(SIZE, std::vector<Complex>(SIZE));
    std::vector<std::vector<Complex>> T_c(SIZE, std::vector<Complex>(SIZE));
    
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            G_c[i][j] = Complex(G[i][j], 0);
            T_c[i][j] = Complex(T[i][j], 0);
        }
    
    std::cout << "Computing FFT(G)...\n";
    fft2d(G_c, false);
    std::cout << "Computing FFT(T)...\n";
    fft2d(T_c, false);
    
    // 4. Cross-correlation: S = IFFT(conj(G) * T)
    // Это и есть классическая реконструкция coded aperture
    std::cout << "Computing cross-correlation S = G ⊛ T...\n";
    std::vector<std::vector<Complex>> S_c(SIZE, std::vector<Complex>(SIZE));
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j)
            S_c[i][j] = std::conj(G_c[i][j]) * T_c[i][j];
    
    fft2d(S_c, true);
    
    // 5. Извлечение результата
    std::vector<std::vector<double>> S(SIZE, std::vector<double>(SIZE));
    double max_s = -1e30, min_s = 1e30;
    int max_i = 0, max_j = 0;
    double sum_s = 0;
    
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j) {
            S[i][j] = S_c[i][j].real();
            sum_s += S[i][j];
            if (S[i][j] > max_s) {
                max_s = S[i][j];
                max_i = i;
                max_j = j;
            }
            if (S[i][j] < min_s) min_s = S[i][j];
        }
    
    // 6. fftshift
    fftshift(S);
    
    max_s = S[0][0];
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j)
            if (S[i][j] > max_s) {
                max_s = S[i][j];
                max_i = i;
                max_j = j;
            }
    
    // 7. Статистика
    double mean_s = sum_s / (SIZE * SIZE);
    double var_s = 0;
    for (int i = 0; i < SIZE; ++i)
        for (int j = 0; j < SIZE; ++j)
            var_s += (S[i][j] - mean_s) * (S[i][j] - mean_s);
    var_s /= (SIZE * SIZE);
    double snr = (max_s - mean_s) / (std::sqrt(var_s) + 1e-10);
    
    std::cout << "\n=== RECONSTRUCTION RESULT ===\n";
    std::cout << "Peak position (after fftshift): (" << max_i << ", " << max_j << ")\n";
    std::cout << "Peak value: " << max_s << "\n";
    std::cout << "Center: (" << SIZE/2 << ", " << SIZE/2 << ")\n";
    std::cout << "Offset from center: (" << (max_i - SIZE/2) << ", " 
              << (max_j - SIZE/2) << ") pixels\n";
    std::cout << "  In source plane (44.2 mkm/pix): (" 
              << (max_i - SIZE/2) * 0.0442 << ", " 
              << (max_j - SIZE/2) * 0.0442 << ") mm\n";
    std::cout << "Mean: " << mean_s << "\n";
    std::cout << "Std dev: " << std::sqrt(var_s) << "\n";
    std::cout << "SNR (peak - mean) / std: " << snr << "\n\n";
    
    // 8. Сохранение
    save_pgm(S, "./reconstruction_classic.pgm");
    std::cout << "Saved: ./reconstruction_classic.pgm\n";
    
    std::ofstream s_txt("./reconstruction_classic.txt");
    s_txt.precision(6);
    for (int i = 0; i < SIZE; ++i) {
        for (int j = 0; j < SIZE; ++j) {
            s_txt << S[i][j];
            if (j < SIZE - 1) s_txt << "\t";
        }
        s_txt << "\n";
    }
    s_txt.close();
    std::cout << "Saved: ./reconstruction_classic.txt\n\n";
    
    // 9. Интерпретация
    std::cout << "=== INTERPRETATION ===\n";
    if (snr > 10) {
        std::cout << "✓ EXCELLENT! Source detected with high confidence.\n";
    } else if (snr > 3) {
        std::cout << "○ Source detected, but SNR is moderate.\n";
    } else {
        std::cout << "✗ Source not clearly detected. Check decoder quality.\n";
    }
    
    std::cout << "\n=== Completed ===\n";
    return 0;
}
