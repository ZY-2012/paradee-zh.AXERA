#pragma once
// Tiny WAV writer + text file helpers (24 kHz mono s16 output).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace paradee {

inline bool write_wav(const std::string& path, const std::vector<float>& x, int sr) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t n = static_cast<uint32_t>(x.size());
    const uint32_t data_bytes = n * 2;
    uint32_t riff = 36 + data_bytes, fmt_size = 16;
    uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
    uint32_t rate = static_cast<uint32_t>(sr), byte_rate = rate * 2;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVE", 1, 4, f);
    std::fwrite("fmt ", 1, 4, f); std::fwrite(&fmt_size, 4, 1, f);
    std::fwrite(&fmt, 2, 1, f); std::fwrite(&ch, 2, 1, f); std::fwrite(&rate, 4, 1, f);
    std::fwrite(&byte_rate, 4, 1, f); std::fwrite(&align, 2, 1, f); std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&data_bytes, 4, 1, f);
    std::vector<int16_t> pcm(n);
    for (uint32_t i = 0; i < n; ++i) {
        float v = x[i];
        if (v < -1.f) v = -1.f;
        if (v > 1.f) v = 1.f;
        pcm[i] = static_cast<int16_t>(v * 32767.f + (v >= 0 ? 0.5f : -0.5f));
    }
    std::fwrite(pcm.data(), 2, n, f);
    std::fclose(f);
    return true;
}

inline std::string read_text(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}

}  // namespace paradee
