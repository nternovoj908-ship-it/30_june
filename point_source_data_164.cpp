#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>
#include <chrono>
#include <omp.h>
#include <cstdint>ы

// Геометрические параметры
const double f_base = 17.2;
const double d = 4.2;

// Размер
const int DETECTOR_SIZE_Y = 256;
const int DETECTOR_SIZE_X = 256;
const int SOURCE_SIZE_Y = 164;
const int SOURCE_SIZE_X = 164;

// Настройки
const std::string BINARY_OUTPUT_DIR = "./precomputed_tengrams_bin_164_90";
const std::string IMAGE_OUTPUT_DIR = "./precomputed_tengrams_images";  // ← НОВОЕ: папка для изображений
const double F_CURRENT = f_base;

// ============================================================================
// === ФУНКЦИЯ ГЕНЕРАЦИИ ОДНОЙ ТЕНЕГРАММЫ =====================================
// ============================================================================

void generate_aux_tengram(
    const std::vector<std::vector<int>>& mask,
    double f_current,
    int source_y, int source_x,
    std::vector<std::vector<int>>& aux_tengram)
{
    int MASK_SIZE_Y = mask.size();
    int MASK_SIZE_X = (MASK_SIZE_Y > 0) ? mask[0].size() : 0;
    
    // Очистка
    for (int i = 0; i < DETECTOR_SIZE_Y; ++i)
        for (int j = 0; j < DETECTOR_SIZE_X; ++j)
            aux_tengram[i][j] = 0;
    
    for (int mx = 0; mx < MASK_SIZE_Y; ++mx) {
        for (int my = 0; my < MASK_SIZE_X; ++my) {
            if (mask[mx][my] == 0) {
                double mx_centered =  0.335*(mx - MASK_SIZE_Y / 2); //0.8*0.4125
                double my_centered =  0.335*(my - MASK_SIZE_X / 2);

                int sx_centered = (source_x - SOURCE_SIZE_X / 2); //0.3306*6.4*
                int sy_centered = (source_y - SOURCE_SIZE_Y / 2);

                double proj_x = (+1) * (sx_centered + (sx_centered - my_centered) * (f_current + d) / f_current);
                double proj_y = (+1) * (sy_centered + (sy_centered - mx_centered) * (f_current + d) / f_current);

                int det_x = static_cast<int>(round(proj_x + DETECTOR_SIZE_X / 2));
                int det_y = static_cast<int>(round(proj_y + DETECTOR_SIZE_Y / 2));

                if (det_x >= 0 && det_x < DETECTOR_SIZE_X && det_y >= 0 && det_y < DETECTOR_SIZE_Y) {
                    aux_tengram[det_y][det_x]++;
                }
            }
        }
    }
}

// ============================================================================
// === НОВАЯ ФУНКЦИЯ: СОХРАНЕНИЕ ТЕНЕГРАММЫ КАК ИЗОБРАЖЕНИЯ (PGM) =============
// ============================================================================

void save_tengram_as_image(
    const std::vector<std::vector<int>>& aux_tengram,
    const std::string& filename,
    int source_y, int source_x)
{
    // Находим максимум для нормализации
    int max_value = 0;
    int nonzero_count = 0;
    for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
        for (int j = 0; j < DETECTOR_SIZE_X; ++j) {
            if (aux_tengram[i][j] > max_value) {
                max_value = aux_tengram[i][j];
            }
            if (aux_tengram[i][j] > 0) {
                nonzero_count++;
            }
        }
    }
    
    // Сохраняем в формате PGM (grayscale)
    std::ofstream pgm_file(filename);
    if (!pgm_file.is_open()) {
        std::cerr << "Error: Cannot create " << filename << "\n";
        return;
    }
    
    pgm_file << "P2\n";  // ASCII grayscale
    pgm_file << DETECTOR_SIZE_X << " " << DETECTOR_SIZE_Y << "\n";
    pgm_file << "255\n";  // Максимальное значение
    
    for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
        for (int j = 0; j < DETECTOR_SIZE_X; ++j) {
            // Нормализация: 0 = чёрный (нет сигнала), 255 = белый (максимум)
            int gray = (max_value > 0)
                ? static_cast<int>(round(255.0 - aux_tengram[i][j] / static_cast<double>(max_value) * 255.0))
                : 0;
            pgm_file << gray << " ";
        }
        pgm_file << "\n";
    }
    pgm_file.close();
    
    std::cout << "  Saved image: " << filename << "\n";
    std::cout << "    Source position: (" << source_y << ", " << source_x << ")\n";
    std::cout << "    Detector size: " << DETECTOR_SIZE_Y << "x" << DETECTOR_SIZE_X << "\n";
    std::cout << "    Max value: " << max_value << "\n";
    std::cout << "    Non-zero pixels: " << nonzero_count << " / " << (DETECTOR_SIZE_Y * DETECTOR_SIZE_X) << "\n";
}

// ============================================================================
// === ОСНОВНАЯ ПРОГРАММА =====================================================
// ============================================================================

int main()
{
    std::cout << "=== Precomputed Tengrams Binary Generator (Single Slice) ===\n";
    std::cout << "Source size: " << SOURCE_SIZE_Y << "x" << SOURCE_SIZE_X << "\n";
    std::cout << "Detector size: " << DETECTOR_SIZE_Y << "x" << DETECTOR_SIZE_X << "\n";
    std::cout << "f value: " << F_CURRENT << "\n\n";
    
    size_t bytes_per_tengram = DETECTOR_SIZE_Y * DETECTOR_SIZE_X * sizeof(int);
    size_t total_tengrams = SOURCE_SIZE_Y * SOURCE_SIZE_X;
    size_t bytes_per_slice = total_tengrams * bytes_per_tengram;
    
    std::cout << "=== Storage Requirements ===\n";
    std::cout << "  Bytes per tengram: " << bytes_per_tengram << " (" << (bytes_per_tengram / 1024) << " KB)\n";
    std::cout << "  Tengrams per slice: " << total_tengrams << "\n";
    std::cout << "  Size per slice file: " << (bytes_per_slice / (1024.0*1024.0*1024.0)) << " GB\n";
    std::cout << "\n⚠️  WARNING: This will generate VERY LARGE file!\n";
    std::cout << "Press Enter to continue or Ctrl+C to cancel...\n";
    std::cin.get();
    
    std::filesystem::create_directories(BINARY_OUTPUT_DIR);
    std::filesystem::create_directories(IMAGE_OUTPUT_DIR);  // ← НОВОЕ: создаём папку для изображений
    
    // Загрузка маски
    std::ifstream mask_file("./mask-mura-expanded_20_90.txt");
    if (!mask_file.is_open()) {
        std::cerr << "Cannot open mask-mura-expanded.txt\n";
        return 1;
    }
    std::vector<std::vector<int>> mask;
    std::string line;
    while (std::getline(mask_file, line)) {
        std::istringstream iss(line);
        std::vector<int> row;
        int val;
        while (iss >> val) row.push_back(val);
        mask.push_back(row);
    }
    mask_file.close();

    std::cout << "Mask loaded: " << mask.size() << " x " << mask[0].size() << "\n\n";
    
    std::string filename = BINARY_OUTPUT_DIR + "/tengrams_slice_" + 
                           std::to_string(static_cast<int>(F_CURRENT * 10)) + ".bin";
    
    std::ofstream bin_file(filename, std::ios::binary);
    if (!bin_file.is_open()) {
        std::cerr << "Error: Cannot create " << filename << "\n";
        return 1;
    }
    
    // === ЗАГОЛОВОК ФАЙЛА ===
    int32_t header[6];
    header[0] = SOURCE_SIZE_Y;
    header[1] = SOURCE_SIZE_X;
    header[2] = DETECTOR_SIZE_Y;
    header[3] = DETECTOR_SIZE_X;
    header[4] = static_cast<int32_t>(F_CURRENT * 100);
    header[5] = 1;
    bin_file.write(reinterpret_cast<char*>(header), sizeof(header));
    
    auto slice_start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<int>> aux_tengram(DETECTOR_SIZE_Y, std::vector<int>(DETECTOR_SIZE_X));
    
    // Координаты для сохранения изображений
    int first_source_y = 0;
    int first_source_x = 0;
    int center_source_y = SOURCE_SIZE_Y / 2;
    int center_source_x = SOURCE_SIZE_X / 2;
    
    bool saved_first = false;
    bool saved_center = false;
    
    // === ГЕНЕРАЦИЯ И ЗАПИСЬ ===
    for (int sy = 0; sy < SOURCE_SIZE_Y; ++sy) {
        for (int sx = 0; sx < SOURCE_SIZE_X; ++sx) {
            
            generate_aux_tengram(mask, F_CURRENT, sy, sx, aux_tengram);
            
            // === НОВОЕ: Сохраняем изображения для первого и центрального источника ===
            if (!saved_first && sy == first_source_y && sx == first_source_x) {
                std::string img_filename = IMAGE_OUTPUT_DIR + "/tengram_first_source_" + 
                                          std::to_string(first_source_y) + "_" + 
                                          std::to_string(first_source_x) + ".pgm";
                save_tengram_as_image(aux_tengram, img_filename, first_source_y, first_source_x);
                saved_first = true;
            }
            
            if (!saved_center && sy == center_source_y && sx == center_source_x) {
                std::string img_filename = IMAGE_OUTPUT_DIR + "/tengram_center_source_" + 
                                          std::to_string(center_source_y) + "_" + 
                                          std::to_string(center_source_x) + ".pgm";
                save_tengram_as_image(aux_tengram, img_filename, center_source_y, center_source_x);
                saved_center = true;
            }
            // =================================================================
            
            // Запись тенеграммы в бинарный файл
            for (int i = 0; i < DETECTOR_SIZE_Y; ++i) {
                bin_file.write(reinterpret_cast<const char*>(aux_tengram[i].data()), 
                               DETECTOR_SIZE_X * sizeof(int));
            }
            
            // Прогресс
            int pos = sy * SOURCE_SIZE_X + sx;
            if (pos % 10000 == 0) {
                double percent = 100.0 * pos / (SOURCE_SIZE_Y * SOURCE_SIZE_X);
                std::cout << "  Progress: " << pos << "/" << (SOURCE_SIZE_Y * SOURCE_SIZE_X) 
                          << " (" << percent << "%)\n";
            }
        }
    }
    
    bin_file.close();
    
    auto slice_time = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - slice_start).count();
    
    std::cout << "\n  Generation time: " << slice_time << "s\n";
    std::cout << "  Saved binary: " << filename << "\n";
    std::cout << "  Binary file size: " << (bytes_per_slice / (1024.0*1024.0*1024.0)) << " GB\n";
    std::cout << "  Saved images in: " << IMAGE_OUTPUT_DIR << "/\n";
    std::cout << "\n=== Binary Generation Completed ===\n";
    
    return 0;
}
