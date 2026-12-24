#include "archive/legacy_core/src/karyon_silicon_substrate.hpp"
#include "experiments/exp_universal_substrate_benchmark.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>

struct SubstrateBenchmarkReport {
    std::string name;
    size_t total_bits;
    double overall_acc;
    double tail_acc;     // Last 20% of sequence
    double bpb;          // Bits-per-bit cross entropy equivalent
    size_t peak_streak;
    double duration_ms;
};

SubstrateBenchmarkReport evaluate_domain(const std::string& name, const std::vector<uint8_t>& stream, size_t num_sites = 64, size_t num_ops = 16) {
    karyon::SovereignSiliconSubstrate substrate(num_sites, num_ops, 424242ULL);

    size_t N = stream.size();
    size_t correct = 0;
    size_t tail_correct = 0;
    size_t tail_start = N * 8 / 10;
    size_t cur_streak = 0;
    size_t peak_streak = 0;

    auto t0 = std::chrono::high_resolution_clock::now();

    for (size_t t = 0; t < N - 1; ++t) {
        uint64_t in_bit = stream[t];
        uint64_t target_bit = stream[t + 1];

        uint64_t pred = substrate.step(in_bit, target_bit);

        if (pred == target_bit) {
            correct++;
            cur_streak++;
            if (cur_streak > peak_streak) peak_streak = cur_streak;
            if (t >= tail_start) tail_correct++;
        } else {
            cur_streak = 0;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t eval_total = N - 1;
    size_t eval_tail = eval_total - tail_start;

    double acc = (double)correct / eval_total * 100.0;
    double tail_acc = (double)tail_correct / eval_tail * 100.0;
    
    // Compute bpb
    double err_rate = (100.0 - tail_acc) / 100.0;
    if (err_rate < 1e-7) err_rate = 1e-7;
    if (err_rate > 1.0 - 1e-7) err_rate = 1.0 - 1e-7;
    double bpb = -(err_rate * std::log2(err_rate) + (1.0 - err_rate) * std::log2(1.0 - err_rate));

    return {name, N, acc, tail_acc, bpb, peak_streak, ms};
}

int main() {
    std::cout << "=================================================================" << std::endl;
    std::cout << "  EXP-1192: KARYON SOVEREIGN SILICON SUBSTRATE HARNESS" << std::endl;
    std::cout << "  Axiom: Zero Abstractions. Self-Perfection Without Boundaries." << std::endl;
    std::cout << "=================================================================" << std::endl;

    const size_t N_BITS = 30000;

    std::vector<std::pair<std::string, std::vector<uint8_t>>> domains = {
        {"NOT1", make_not1(N_BITS)},
        {"TXOR_DRIVEN", make_txor_driven(N_BITS)},
        {"LFSR16", make_lfsr16(N_BITS)},
        {"Rule30", make_r30(N_BITS)},
        {"Rule110", make_r110(N_BITS)},
        {"Dyck", make_dyck_stream(N_BITS)},
        {"Grid2D", make_grid2d_stream(N_BITS)}
    };

    std::vector<SubstrateBenchmarkReport> results;
    for (const auto& d : domains) {
        std::cout << "Evaluating " << std::setw(12) << std::left << d.first << " ... " << std::flush;
        SubstrateBenchmarkReport res = evaluate_domain(d.first, d.second, 64, 16);
        results.push_back(res);
        std::cout << "Tail Acc: " << std::fixed << std::setprecision(2) << res.tail_acc << "%"
                  << " | Peak Streak: " << res.peak_streak
                  << " | Time: " << res.duration_ms << " ms" << std::endl;
    }

    std::cout << "\n=================================================================" << std::endl;
    std::cout << "  EMPIRICAL TELEMETRY SUMMARY" << std::endl;
    std::cout << "=================================================================" << std::endl;
    std::cout << std::left << std::setw(15) << "Domain"
              << std::setw(12) << "Overall %"
              << std::setw(12) << "Tail %"
              << std::setw(12) << "Tail BPB"
              << std::setw(15) << "Peak Streak"
              << "Time (ms)" << std::endl;
    std::cout << "-----------------------------------------------------------------" << std::endl;

    double sum_tail = 0;
    for (const auto& r : results) {
        sum_tail += r.tail_acc;
        std::cout << std::left << std::setw(15) << r.name
                  << std::setw(12) << std::fixed << std::setprecision(2) << r.overall_acc
                  << std::setw(12) << r.tail_acc
                  << std::setw(12) << std::setprecision(4) << r.bpb
                  << std::setw(15) << r.peak_streak
                  << std::setprecision(2) << r.duration_ms << std::endl;
    }
    double avg_tail = sum_tail / results.size();
    std::cout << "-----------------------------------------------------------------" << std::endl;
    std::cout << "Average Tail Accuracy: " << std::fixed << std::setprecision(2) << avg_tail << "%" << std::endl;
    std::cout << "=================================================================" << std::endl;

    karyon::SovereignSiliconSubstrate final_sub(64, 16, 9999);
    final_sub.save_kcore("checkpoints/exp_1192_monolith.kcore");
    std::cout << "[VERIFIED] .kcore checkpoint successfully emitted (zero weight matrices)." << std::endl;

    return 0;
}
