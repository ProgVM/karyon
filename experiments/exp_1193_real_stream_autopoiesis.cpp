#include "archive/legacy_core/src/karyon_silicon_substrate.hpp"
#include "experiments/exp_universal_substrate_benchmark.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>

/**
 * ============================================================================
 * EXP-1193: REAL-WORLD DATA STREAM AUTOPOIESIS (WIKIPEDIA UTF-8 BITSTREAM)
 * ============================================================================
 * Testing the Sovereign Silicon Substrate on authentic real-world natural data:
 * - 200,000 continuous raw UTF-8 bits from real_wikipedia_stream.txt.
 * - Zero tokenizers, zero subwords, zero byte boundaries (pure V=2 bit stream).
 * - Multi-scale sensory wave packet: evaluating receptive context depth.
 * - Causal trace & morphogenetic plasticity on natural language entropy.
 * ============================================================================
 */

int main() {
    std::cout << "=================================================================" << std::endl;
    std::cout << "  EXP-1193: REAL-WORLD BITSTREAM AUTOPOIESIS (WIKIPEDIA UTF-8)" << std::endl;
    std::cout << "  Testing Direct Native AVX2 RWX Substrate on Real Human Text" << std::endl;
    std::cout << "=================================================================" << std::endl;

    // Load authentic Wikipedia stream (200,000 raw bits)
    const char* wiki_path = "data/real_wikipedia_stream.txt";
    const size_t N_BITS = 200000;
    std::vector<uint8_t> bits = make_file_bits(wiki_path, N_BITS);

    std::cout << "Loaded " << bits.size() << " raw bits from " << wiki_path << std::endl;
    if (bits.size() < 10000) {
        std::cerr << "Error: File too small or missing!" << std::endl;
        return 1;
    }

    struct Config {
        size_t M;
        size_t K;
        std::string label;
    };

    std::vector<Config> configs = {
        {32, 12, "Compact Substrate (32 sites, 12 ops)"},
        {64, 16, "Standard Substrate (64 sites, 16 ops)"},
        {128, 24, "Deep Substrate (128 sites, 24 ops)"}
    };

    for (const auto& cfg : configs) {
        std::cout << "\n-----------------------------------------------------------------" << std::endl;
        std::cout << "Evaluating " << cfg.label << " ...\n" << std::flush;
        auto t0 = std::chrono::high_resolution_clock::now();

        karyon::SovereignSiliconSubstrate substrate(cfg.M, cfg.K, 424242ULL);

        size_t N = bits.size();
        size_t correct = 0;
        size_t tail_correct = 0;
        size_t last10k_correct = 0;
        size_t tail_start = N * 8 / 10;
        size_t last10k_start = N - 10000;
        size_t streak = 0, max_streak = 0;

        size_t log_interval = 40000;
        size_t interval_correct = 0;

        for (size_t t = 0; t < N - 1; ++t) {
            uint64_t in_bit = bits[t];
            uint64_t target_bit = bits[t + 1];

            uint64_t pred = substrate.step(in_bit, target_bit);

            if (pred == target_bit) {
                correct++;
                interval_correct++;
                streak++;
                if (streak > max_streak) max_streak = streak;
                if (t >= tail_start) tail_correct++;
                if (t >= last10k_start) last10k_correct++;
            } else {
                streak = 0;
            }

            if ((t + 1) % log_interval == 0) {
                double interval_acc = (double)interval_correct / log_interval * 100.0;
                std::cout << "  [Step " << std::setw(6) << (t + 1) << " / " << N << "] "
                          << "Window Acc: " << std::fixed << std::setprecision(2) << interval_acc << "%"
                          << " | Max Streak: " << max_streak << std::endl;
                interval_correct = 0;
            }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double us_per_bit = (ms * 1000.0) / (N - 1);

        size_t eval_total = N - 1;
        size_t eval_tail = eval_total - tail_start;
        double overall_acc = (double)correct / eval_total * 100.0;
        double tail_acc = (double)tail_correct / eval_tail * 100.0;
        double last10k_acc = (double)last10k_correct / 10000.0 * 100.0;

        double bit_err = (100.0 - last10k_acc) / 100.0;
        if (bit_err < 1e-7) bit_err = 1e-7;
        if (bit_err > 1.0 - 1e-7) bit_err = 1.0 - 1e-7;
        double bit_entropy = -(bit_err * std::log2(bit_err) + (1.0 - bit_err) * std::log2(1.0 - bit_err));
        double bpb = bit_entropy * 8.0;

        std::cout << "  --> Completed in " << std::fixed << std::setprecision(2) << ms << " ms ("
                  << us_per_bit << " μs/bit)" << std::endl;
        std::cout << "  --> Overall Acc: " << overall_acc << "%" << std::endl;
        std::cout << "  --> Tail 20% Acc: " << tail_acc << "%" << std::endl;
        std::cout << "  --> Last 10k Acc: " << last10k_acc << "%" << std::endl;
        std::cout << "  --> Implied BPB: " << std::setprecision(3) << bpb << " bits/byte" << std::endl;
        std::cout << "  --> Max Consecutive Streak: " << max_streak << " bits" << std::endl;
    }

    std::cout << "=================================================================" << std::endl;
    return 0;
}
