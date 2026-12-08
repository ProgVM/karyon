#pragma once
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <string>

// ============================================================================
// DIVERSE MULTI-DOMAIN BENCHMARK SUITE FOR KARYON SOVEREIGN BIT SUBSTRATE
// ============================================================================

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Domain 1: NOT1 (1-bit Inversion Oscillator)
static std::vector<uint8_t> make_not1(size_t n_bits) {
    std::vector<uint8_t> b(n_bits);
    for (size_t i = 0; i < n_bits; ++i) b[i] = (uint8_t)(i & 1U);
    return b;
}

// Domain 2: TXOR_driven* (Phase-Alternating Driven XOR)
static std::vector<uint8_t> make_txor_driven(size_t n_bits, uint64_t seed = 424242ULL) {
    std::vector<uint8_t> b(n_bits); uint64_t rng = seed;
    for (size_t i = 0; i < n_bits; ++i) {
        if ((i & 1U) == 0 || i < 6) b[i] = (uint8_t)(splitmix64(rng) & 1U);
        else b[i] = b[i - 1] ^ b[i - 3];
    }
    return b;
}

// Domain 3: LFSR16 (Deep Linear Recurrence & Multi-Tap Parity)
static std::vector<uint8_t> make_lfsr16(size_t n_bits, uint64_t seed = 0xACE1ULL) {
    std::vector<uint8_t> b(n_bits); uint16_t s = (uint16_t)(seed & 0xFFFFU); if (!s) s = 1U;
    for (size_t i = 0; i < n_bits; ++i) {
        b[i] = (uint8_t)(s & 1U);
        uint16_t fb = ((s >> 0) ^ (s >> 2) ^ (s >> 3) ^ (s >> 5)) & 1U;
        s = (uint16_t)((s >> 1) | (fb << 15));
    }
    return b;
}

// Domain 4: Rule 30 (Chaotic Non-Linear Cellular Automaton)
static std::vector<uint8_t> make_r30(size_t n_bits, uint64_t seed = 987654321ULL) {
    std::vector<uint8_t> b(n_bits); uint64_t state = splitmix64(seed); if (!state) state = 1ULL;
    for (size_t i = 0; i < n_bits; ++i) {
        int col = (int)(i & 63U);
        b[i] = (uint8_t)((state >> col) & 1ULL);
        if (col == 63) {
            uint64_t nxt = 0;
            for (int c = 0; c < 64; ++c) {
                uint8_t L = (state >> ((c + 63) & 63)) & 1ULL;
                uint8_t C = (state >> c) & 1ULL;
                uint8_t R = (state >> ((c + 1) & 63)) & 1ULL;
                nxt |= ((uint64_t)((30U >> ((L << 2) | (C << 1) | R)) & 1U) << c);
            }
            state = nxt;
        }
    }
    return b;
}

// Domain 5: Rule 110 (Turing-Complete Non-Linear Cellular Automaton)
static std::vector<uint8_t> make_r110(size_t n_bits, uint64_t seed = 987654321ULL) {
    std::vector<uint8_t> b(n_bits); uint64_t state = splitmix64(seed); if (!state) state = 1ULL;
    for (size_t i = 0; i < n_bits; ++i) {
        int col = (int)(i & 63U);
        b[i] = (uint8_t)((state >> col) & 1ULL);
        if (col == 63) {
            uint64_t nxt = 0;
            for (int c = 0; c < 64; ++c) {
                uint8_t L = (state >> ((c + 63) & 63)) & 1ULL;
                uint8_t C = (state >> c) & 1ULL;
                uint8_t R = (state >> ((c + 1) & 63)) & 1ULL;
                nxt |= ((uint64_t)((110U >> ((L << 2) | (C << 1) | R)) & 1U) << c);
            }
            state = nxt;
        }
    }
    return b;
}

// Domain 6: Dyck_Counter (Nested Parentheses / Stack Depth Stream)
static std::vector<uint8_t> make_dyck_stream(size_t n_bits, uint64_t seed = 123456789ULL) {
    std::vector<uint8_t> b(n_bits); uint64_t rng = seed;
    int depth = 0;
    for (size_t i = 0; i < n_bits; ++i) {
        uint8_t bit = 0;
        if (depth == 0) bit = 1;
        else if (depth >= 12) bit = 0;
        else bit = (uint8_t)(splitmix64(rng) & 1U);
        b[i] = bit;
        depth += (bit ? 1 : -1);
    }
    return b;
}

// Domain 7: Grid2D_Nav (Spatial 2D Sensorimotor Navigation Stream)
static std::vector<uint8_t> make_grid2d_stream(size_t n_bits, uint64_t seed = 555555ULL) {
    std::vector<uint8_t> b(n_bits); uint64_t rng = seed;
    constexpr int W = 16, H = 16;
    uint8_t maze[W][H];
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            maze[x][y] = (x == 0 || y == 0 || x == W-1 || y == H-1 || ((x*3 + y*7) % 5 == 0)) ? 1 : 0;
        }
    }
    int px = 1, py = 1, dir = 0;
    size_t idx = 0;
    while (idx < n_bits) {
        uint8_t sn = maze[px][std::max(0, py - 1)];
        uint8_t se = maze[std::min(W - 1, px + 1)][py];
        uint8_t ss = maze[px][std::min(H - 1, py + 1)];
        uint8_t sw = maze[std::max(0, px - 1)][py];

        int nxt_dir = (int)(splitmix64(rng) % 4ULL);
        int nx = px + (nxt_dir == 1 ? 1 : (nxt_dir == 3 ? -1 : 0));
        int ny = py + (nxt_dir == 2 ? 1 : (nxt_dir == 0 ? -1 : 0));
        if (nx >= 0 && nx < W && ny >= 0 && ny < H && maze[nx][ny] == 0) {
            px = nx; py = ny; dir = nxt_dir;
        }

        uint8_t frame[6] = {sn, se, ss, sw, (uint8_t)(dir & 1), (uint8_t)((dir >> 1) & 1)};
        for (int k = 0; k < 6 && idx < n_bits; ++k) b[idx++] = frame[k];
    }
    return b;
}

// Domain 8: Wikipedia Stream (Real-World High-Entropy Natural Text UTF-8)
static std::vector<uint8_t> make_file_bits(const char* path, size_t n_bits) {
    std::vector<uint8_t> b(n_bits);
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        uint64_t rng = 77777ULL;
        for (size_t i = 0; i < n_bits; ++i) b[i] = (uint8_t)((splitmix64(rng) & 0xFF) > 100);
        return b;
    }
    size_t n_bytes = (n_bits + 7) / 8;
    std::vector<uint8_t> buf(n_bytes);
    f.read((char*)buf.data(), n_bytes);
    size_t got = (size_t)f.gcount();
    if (got == 0) got = 1;
    for (size_t i = 0; i < n_bits; ++i) b[i] = (buf[(i >> 3) % got] >> (7 - (i & 7))) & 1U;
    return b;
}

struct DomainResult {
    std::string domain_name;
    double first_half_acc;
    double tail_half_acc;
    double last_10k_acc;
    double odd_tick_acc;
    size_t final_bits;
    double us_per_bit;
};

class ISubstrateEngine {
public:
    virtual ~ISubstrateEngine() = default;
    virtual void reset() = 0;
    virtual DomainResult run_domain(const std::string& name, const std::vector<uint8_t>& stream) = 0;
};

static void execute_full_suite(ISubstrateEngine& engine, size_t stream_len = 400000) {
    std::cout << "\n====================================================================================\n";
    std::cout << "  KARYON SOVEREIGN UNIVERSAL BENCHMARK SUITE (8 DIVERSE DOMAINS, N=" << stream_len << " bits)\n";
    std::cout << "====================================================================================\n";

    std::vector<std::pair<std::string, std::vector<uint8_t>>> suite = {
        {"1. NOT1 Oscillator",      make_not1(stream_len)},
        {"2. TXOR Driven",          make_txor_driven(stream_len)},
        {"3. LFSR16 Recurrence",    make_lfsr16(stream_len)},
        {"4. Rule 30 Chaos",        make_r30(stream_len)},
        {"5. Rule 110 Automaton",   make_r110(stream_len)},
        {"6. Dyck Stack Stream",    make_dyck_stream(stream_len)},
        {"7. Grid2D Navigation",    make_grid2d_stream(stream_len)},
        {"8. Wikipedia UTF-8",      make_file_bits("data/real_wikipedia_stream.txt", stream_len)}
    };

    double total_score = 0.0;
    for (const auto& [name, stream] : suite) {
        engine.reset();
        auto r = engine.run_domain(name, stream);
        std::cout << "  " << std::left << std::setw(24) << r.domain_name
                  << " | First: " << std::fixed << std::setprecision(2) << std::setw(6) << r.first_half_acc << "%"
                  << " | Tail: " << std::setw(6) << r.tail_half_acc << "%"
                  << " | Last10k: " << std::setw(6) << r.last_10k_acc << "%"
                  << " | Bits: " << std::setw(5) << r.final_bits
                  << " | Speed: " << std::setprecision(2) << std::setw(5) << r.us_per_bit << " us/b\n" << std::flush;
        total_score += r.tail_half_acc;
    }
    std::cout << "------------------------------------------------------------------------------------\n";
    std::cout << "  AVERAGE SUITE TAIL ACCURACY: " << std::fixed << std::setprecision(2) << (total_score / suite.size()) << "%\n";
    std::cout << "====================================================================================\n\n";
}
