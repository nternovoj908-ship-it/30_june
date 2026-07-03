#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>
#include <chrono>
#include <omp.h>
#include <cstdint>
#include <iomanip>
#include <algorithm>

// Геометрические параметры

const double d = 4.2;

// Размеры
const int DETECTOR_SIZE_Y = 256;
const int DETECTOR_SIZE_X = 256;
const int SOURCE_SIZE_Y = 164;
const int SOURCE_SIZE_X = 164;

// ============================================================================
// === НАСТРОЙКИ РЕКОНСТРУКЦИИ ================================================
// ============================================================================

const std::string INPUT_TENGRAM_DIR ="../geant_source/runs_point_R=0.05_ex2";
const std::string BINARY_FILES_DIR = "../bin_files/precomputed_tengrams_bin_164_90";  // ← Папка с бин файлами
const std::string OUTPUT_DIR = "../recon_files/geant_far_point_R=0.05_ex2";
// === Массив расстояний для срезов (в см) ===
// Измените этот массив — имена файлов подстроятся автоматически!
const double SLICE_F_VALUES[] = {17.2, 17.3, 15.2, 16.2, 15.2};
const int NUM_SLICES = 2;  // Должно соответствовать количеству элементов в SLICE_F_VALUES[]

// === НАСТРОЙКИ ОПТИМИЗАЦИИ ===
const int START_FILE_INDEX = 0;
const int SAVE_PGM_FOR_FIRST_N = 3;
const int SAVE_AUX_TENGRAM = 1;
// =============================

// ============================================================================
// === ФУНКЦИЯ ГЕНЕРАЦИИ ИМЕНИ БИНАРНОГО ФАЙЛА ================================
// ============================================================================

std::string get_binary_filename(double f_value, const std::string& directory) {
    // Умножаем на 10 и преобразуем в целое число
    // 17.2 → 172, 16.2 → 162, и т.д.
    int f_int = static_cast<int>(round(f_value * 10));
    
    // Формируем имя файла: tengrams_slice_172.bin
    return directory + "/tengrams_slice_" + std::to_string(f_int) + ".bin";
}

// ============================================================================
// === КЛАСС ДЛЯ ЗАГРУЗКИ ПРЕДВЫЧИСЛЕННЫХ ТЕНЕГРАММ ===========================
// ============================================================================

class PrecomputedTengramLoader {
private:
    std::string filename;
    int32_t header[4];
    size_t tengram_size;
    size_t header_size;
    bool is_open;
    
    std::vector<std::ifstream*> thread_files;
    int max_threads;
    
public:
    PrecomputedTengramLoader() : is_open(false), max_threads(0) {}
    
    ~PrecomputedTengramLoader() {
        for (auto* f : thread_files) {
            if (f && f->is_open()) {
                f->close();
            }
            delete f;
        }
        thread_files.clear();
    }
    
    bool open(const std::string& fname) {
        filename = fname;
        max_threads = omp_get_max_threads();
        thread_files.resize(max_threads, nullptr);
        
        std::ifstream test_file(filename, std::ios::binary);
        if (!test_file.is_open()) {
            std::cerr << "Error: Cannot open " << filename << "\n";
            is_open = false;
            return false;
        }
        
        test_file.read(reinterpret_cast<char*>(header), sizeof(header));
        
        if (header[0] != SOURCE_SIZE_Y || header[1] != SOURCE_SIZE_X ||
            header[2] != DETECTOR_SIZE_Y || header[3] != DETECTOR_SIZE_X) {
            std::cerr << "Error: Binary file size mismatch!\n";
            is_open = false;
            return false;
        }
        
        tengram_size = header[2] * header[3] * sizeof(int);
        header_size = sizeof(header);
        is_open = true;
        
        test_file.close();
        
        std::cout << "  Binary file loaded: " << filename << "\n";
        std::cout << "  Tengram size: " << (tengram_size / 1024) << " KB\n";
        std::cout << "  Max threads: " << max_threads << "\n";
        return true;
    }
    
    void init_thread_file() {
        int tid = omp_get_thread_num();
        if (tid >= max_threads) tid = 0;
        
        if (thread_files[tid] == nullptr || !thread_files[tid]->is_open()) {
            delete thread_files[tid];
            thread_files[tid] = new std::ifstream(filename, std::ios::binary);
        }
    }
    
    void load(int sx, int sy, std::vector<std::vector<int>>& aux_tengram) {
        if (!is_open) return;
        
        int tid = omp_get_thread_num();
        if (tid >= max_threads) tid = 0;
        
        if (thread_files[tid] == nullptr || !thread_files[tid]->is_open()) {
            init_thread_file();
        }
        
        if (!thread_files[tid]->is_open()) return;
        
        size_t position_idx = sx * SOURCE_SIZE_X + sy;
        size_t offset = header_size + position_idx * tengram_size;
        
        thread_files[tid]->seekg(offset, std::ios::beg);
        
        for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
            thread_files[tid]->read(reinterpret_cast<char*>(aux_tengram[i].data()), 
                          DETECTOR_SIZE_X * sizeof(int));
        }
    }
    
    bool isOpen() const { return is_open; }
};

// ============================================================================
// === ФУНКЦИЯ СОХРАНЕНИЯ ВСПОМОГАТЕЛЬНОЙ ТЕНЕГРАММЫ ==========================
// ============================================================================

void save_aux_tengram(const std::vector<std::vector<int>>& aux_tengram, 
                      const std::string& filename_base) {
    
    std::ofstream txt_file(filename_base + ".txt");
    if (txt_file.is_open()) {
        for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
            for (int j = 0; j < DETECTOR_SIZE_X; ++j) {
                txt_file << aux_tengram[i][j];
                if (j < DETECTOR_SIZE_X - 1) txt_file << "\t";
            }
            txt_file << "\n";
        }
        txt_file.close();
    }
    
    int max_value = 0;
    for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
        for (int j = 0; j < DETECTOR_SIZE_X; ++j) {
            if (aux_tengram[i][j] > max_value) {
                max_value = aux_tengram[i][j];
            }
        }
    }
    
    std::ofstream pgm_file(filename_base + ".pgm");
    if (pgm_file.is_open()) {
        pgm_file << "P2\n" << DETECTOR_SIZE_X << " " << DETECTOR_SIZE_Y << "\n255\n";
        for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
            for (int j = 0; j < DETECTOR_SIZE_X; ++j) {
                int gray = (max_value > 0) 
                    ? static_cast<int>(round(aux_tengram[i][j] / static_cast<double>(max_value) * 255.0))
                    : 255;
                gray = std::max(0, std::min(255, gray));
                pgm_file << gray << " ";
            }
            pgm_file << "\n";
        }
        pgm_file.close();
    }
}

// ============================================================================
// === ФУНКЦИЯ РЕКОНСТРУКЦИИ ОДНОГО СЛОЯ ======================================
// ============================================================================

void reconstruct_single_slice(
    const std::vector<std::vector<double>>& real_tengram,
    PrecomputedTengramLoader& loader,
    double f_current,
    std::vector<std::vector<double>>& source_reconstruction,
    bool save_center_aux = false)
{
    #pragma omp parallel
    {
        loader.init_thread_file();
    }
    
    #pragma omp parallel for collapse(2) schedule(dynamic, 100)
    for (int sx = 0; sx < SOURCE_SIZE_Y; ++sx) {
        for (int sy = 0; sy < SOURCE_SIZE_X; ++sy) {
            std::vector<std::vector<int>> aux_tengram(DETECTOR_SIZE_Y, std::vector<int>(DETECTOR_SIZE_X, 0));

            loader.load(sx, sy, aux_tengram);

            if (save_center_aux && sx == SOURCE_SIZE_Y / 2 && sy == SOURCE_SIZE_X / 2) {
                save_aux_tengram(aux_tengram, "./aux_tengram_center");
            }

            for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
                for (int j = 0; j < DETECTOR_SIZE_X; ++j) {
                    if (aux_tengram[i][j] > 0 && real_tengram[i][j] > 0) {
                        source_reconstruction[sx][sy] += real_tengram[i][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// === ФУНКЦИИ СОХРАНЕНИЯ =====================================================
// ============================================================================

void save_slice_txt(const std::vector<std::vector<double>>& source, 
                    const std::string& filename_base) {
    
    std::ofstream txt_file(filename_base + ".txt");
    if (!txt_file.is_open()) return;
    
    txt_file << std::fixed << std::setprecision(2);
    
    for (int i = 0; i < SOURCE_SIZE_Y; ++i) {
        for (int j = 0; j < SOURCE_SIZE_X; ++j) {
            txt_file << source[i][j];
            if (j < SOURCE_SIZE_X - 1) txt_file << "\t";
        }
        txt_file << "\n";
    }
    txt_file.close();
}

void save_slice_pgm(const std::vector<std::vector<double>>& source, 
                    const std::string& filename_base,
                    double global_max) {
    
    std::ofstream pgm_file(filename_base + ".pgm");
    if (!pgm_file.is_open()) return;
    
    pgm_file << "P2\n" << SOURCE_SIZE_X << " " << SOURCE_SIZE_Y << "\n255\n";
    
    for (int i = 0; i < SOURCE_SIZE_Y; ++i) {
        for (int j = 0; j < SOURCE_SIZE_X; ++j) {
            int gray = (global_max > 0) 
                ? static_cast<int>(round(255 - source[i][j] / global_max * 255.0))
                : 255;
            gray = std::max(0, std::min(255, gray));
            pgm_file << gray << " ";
        }
        pgm_file << "\n";
    }
    pgm_file.close();
}

double find_max_in_slice(const std::vector<std::vector<double>>& source) {
    double max_value = 0.0;
    for (int i = 0; i < SOURCE_SIZE_Y; ++i) {
        for (int j = 0; j < SOURCE_SIZE_X; ++j) {
            if (source[i][j] > max_value) {
                max_value = source[i][j];
            }
        }
    }
    return max_value;
}

bool load_tengram(const std::string& filename, std::vector<std::vector<double>>& tengram) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;
    
    tengram.clear();
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line.find_first_not_of(" \t\n\r") == std::string::npos) continue;
        
        std::istringstream iss(line);
        std::vector<double> row;
        double val;
        while (iss >> val) row.push_back(val);
        
        if (!row.empty()) tengram.push_back(row);
    }
    file.close();
    
    return !tengram.empty();
}

// ============================================================================
// === ОСНОВНАЯ ПРОГРАММА =====================================================
// ============================================================================

int main()
{
    std::cout << "=== Batch Reconstruction (Optimized) ===\n";
    std::cout << "Input: " << INPUT_TENGRAM_DIR << "\n";
    std::cout << "Output: " << OUTPUT_DIR << "\n";
    std::cout << "Start file index: " << START_FILE_INDEX << "\n";
    std::cout << "Save PGM for first " << SAVE_PGM_FOR_FIRST_N << " files\n";
    std::cout << "Save aux tengram: " << (SAVE_AUX_TENGRAM ? "Yes" : "No") << "\n\n";
    
    std::cout << "Slice configuration:\n";
    std::cout << "  Number of slices: " << NUM_SLICES << "\n";
    std::cout << "  F values: ";
    for (int i = 0; i < NUM_SLICES; ++i) {
        std::cout << SLICE_F_VALUES[i] << " ";
    }
    std::cout << "\n\n";
    
    std::filesystem::create_directories(OUTPUT_DIR);
    
    std::cout << "Loading precomputed tengram databases...\n";
    PrecomputedTengramLoader loaders[NUM_SLICES];
    
    // ========================================================================
    // === АВТОМАТИЧЕСКАЯ ГЕНЕРАЦИЯ ИМЁН ФАЙЛОВ НА ОСНОВЕ SLICE_F_VALUES[] ====
    // ========================================================================
    for (int i = 0; i < NUM_SLICES; ++i) {
        // Генерируем имя файла автоматически: SLICE_F_VALUES[i] × 10
        // Например: 17.2 → 172 → tengrams_slice_172.bin
        std::string bin_file = get_binary_filename(SLICE_F_VALUES[i], BINARY_FILES_DIR);
        
        std::cout << "  Slice " << i << " (f=" << SLICE_F_VALUES[i] << "): " << bin_file << "\n";
        
        if (!loaders[i].open(bin_file)) {
            std::cerr << "Error: Cannot open binary file " << bin_file << "\n";
            return 1;
        }
    }
    std::cout << "Done.\n\n";
    
    std::vector<std::string> tengram_files;
    for (const auto& entry : std::filesystem::directory_iterator(INPUT_TENGRAM_DIR)) {
        if (entry.path().extension() == ".txt") {
            tengram_files.push_back(entry.path().string());
        }
    }
    
    std::sort(tengram_files.begin(), tengram_files.end());
    
    std::cout << "Found " << tengram_files.size() << " tengram files\n";
    std::cout << "Starting from index " << START_FILE_INDEX << "\n\n";
    
    if (tengram_files.empty()) {
        std::cerr << "Error: No tengram files found\n";
        return 1;
    }
    
    auto total_start = std::chrono::high_resolution_clock::now();
    int processed_count = 0;
    
    for (int file_idx = START_FILE_INDEX; file_idx < tengram_files.size(); ++file_idx) {
        const auto& tengram_path = tengram_files[file_idx];
        
        std::string filename = std::filesystem::path(tengram_path).filename().stem().string();
        
        if (processed_count < 3 || processed_count % 10 == 0) {
            std::cout << "Processing " << filename << "... ";
            std::cout.flush();
        }
        
        std::vector<std::vector<double>> real_tengram;
        if (!load_tengram(tengram_path, real_tengram)) {
            std::cerr << "  Error: Cannot load " << tengram_path << "\n";
            continue;
        }
        
        if (real_tengram.size() != DETECTOR_SIZE_Y || 
            real_tengram[0].size() != DETECTOR_SIZE_X) {
            std::cerr << "  Warning: Size mismatch, skipping\n";
            continue;
        }
        
        std::string output_subdir = OUTPUT_DIR + "/" + filename;
        std::filesystem::create_directories(output_subdir);
        
        std::vector<std::vector<std::vector<double>>> all_slices(NUM_SLICES);
        
        for (int slice_idx = 0; slice_idx < NUM_SLICES; ++slice_idx) {
            double f_current = SLICE_F_VALUES[slice_idx];
            
            auto slice_start = std::chrono::high_resolution_clock::now();
            
            std::vector<std::vector<double>> source_reconstruction(SOURCE_SIZE_Y, 
                std::vector<double>(SOURCE_SIZE_X, 0.0));
            
            bool save_aux = (SAVE_AUX_TENGRAM && processed_count == 0 && slice_idx == 0);
            reconstruct_single_slice(real_tengram, loaders[slice_idx], f_current, 
                                    source_reconstruction, save_aux);
            
            all_slices[slice_idx] = source_reconstruction;
            
            auto slice_end = std::chrono::high_resolution_clock::now();
            auto slice_time = std::chrono::duration_cast<std::chrono::seconds>(slice_end - slice_start).count();
            
            if (processed_count < 3) {
                std::cout << slice_time << "s ";
            }
        }
        
        double global_max = 0.0;
        for (int slice_idx = 0; slice_idx < NUM_SLICES; ++slice_idx) {
            double slice_max = find_max_in_slice(all_slices[slice_idx]);
            if (slice_max > global_max) global_max = slice_max;
        }
        
        for (int slice_idx = 0; slice_idx < NUM_SLICES; ++slice_idx) {
            std::string filename_base = output_subdir + "/slice_" + std::to_string(slice_idx);
            
            save_slice_txt(all_slices[slice_idx], filename_base);
            
            if (processed_count < SAVE_PGM_FOR_FIRST_N) {
                save_slice_pgm(all_slices[slice_idx], filename_base, global_max);
            }
        }
        
        if (processed_count < 3) {
            std::cout << "Done\n";
        }
        
        processed_count++;
        
        if (processed_count % 10 == 0) {
            auto current = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(current - total_start).count();
            double avg = static_cast<double>(elapsed) / processed_count;
            double remaining = avg * (tengram_files.size() - processed_count - START_FILE_INDEX);
            
            std::cout << "Progress: " << processed_count << "/" << (tengram_files.size() - START_FILE_INDEX) 
                      << " (" << (100.0 * processed_count / (tengram_files.size() - START_FILE_INDEX)) << "%)\n";
            std::cout << "  ETA: " << static_cast<int>(remaining / 60) << "m " 
                      << static_cast<int>(remaining) % 60 << "s\n";
        }
    }
    
    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_time = std::chrono::duration_cast<std::chrono::seconds>(total_end - total_start).count();
    
    std::cout << "\n=== Completed ===\n";
    std::cout << "Files processed: " << processed_count << "\n";
    std::cout << "Total time: " << total_time / 3600 << "h " << (total_time % 3600) / 60 << "m " 
              << (total_time % 60) << "s\n";
    std::cout << "Output: " << OUTPUT_DIR << "/\n";
    
    return 0;
}
