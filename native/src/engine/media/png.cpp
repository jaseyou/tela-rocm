#include "engine/media.h"
#include "engine/media/internal.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail_png(const std::string& what) { throw std::runtime_error("media: " + what); }

struct PngCrcTables {
  std::uint32_t t[8][256]{};
  PngCrcTables() noexcept {
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[0][i] = c;
    }
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = t[0][i];
      for (int k = 1; k < 8; ++k) {
        c = t[0][c & 0xFFu] ^ (c >> 8);
        t[k][i] = c;
      }
    }
  }
};

std::uint32_t crc32_update(std::uint32_t crc, const std::uint8_t* data, std::size_t len) noexcept {
  static const PngCrcTables tbl;
  std::uint32_t c = ~crc;
  std::size_t i = 0;
  while (i + 8 <= len) {
    std::uint32_t lo = 0, hi = 0;
    std::memcpy(&lo, data + i, 4);
    std::memcpy(&hi, data + i + 4, 4);
    lo ^= c;
    c = tbl.t[7][lo & 0xFFu] ^ tbl.t[6][(lo >> 8) & 0xFFu] ^ tbl.t[5][(lo >> 16) & 0xFFu] ^ tbl.t[4][lo >> 24] ^
        tbl.t[3][hi & 0xFFu] ^ tbl.t[2][(hi >> 8) & 0xFFu] ^ tbl.t[1][(hi >> 16) & 0xFFu] ^ tbl.t[0][hi >> 24];
    i += 8;
  }
  for (; i < len; ++i) c = tbl.t[0][(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return ~c;
}

constexpr std::uint32_t k_adler_base = 65521u;

std::uint32_t adler32_update(std::uint32_t adler, const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t s1 = adler & 0xFFFFu;
  std::uint32_t s2 = (adler >> 16) & 0xFFFFu;
  for (std::size_t i = 0; i < len;) {
    const std::size_t n = std::min<std::size_t>(len - i, 5552u);
    for (std::size_t k = 0; k < n; ++k) {
      s1 += data[i + k];
      s2 += s1;
    }
    s1 %= k_adler_base;
    s2 %= k_adler_base;
    i += n;
  }
  return s1 | (s2 << 16);
}

std::uint32_t adler32_combine(std::uint32_t a1, std::uint32_t a2, std::size_t len2) noexcept {
  const std::uint32_t rem = static_cast<std::uint32_t>(len2 % k_adler_base);
  std::uint32_t sum1 = a1 & 0xFFFFu;
  std::uint32_t sum2 = (rem * sum1) % k_adler_base;
  sum1 += (a2 & 0xFFFFu) + k_adler_base - 1u;
  sum2 += ((a1 >> 16) & 0xFFFFu) + ((a2 >> 16) & 0xFFFFu) + k_adler_base - rem;
  if (sum1 >= k_adler_base) sum1 -= k_adler_base;
  if (sum1 >= k_adler_base) sum1 -= k_adler_base;
  if (sum2 >= (k_adler_base << 1)) sum2 -= (k_adler_base << 1);
  if (sum2 >= k_adler_base) sum2 -= k_adler_base;
  return sum1 | (sum2 << 16);
}

struct BitWriter {
  std::vector<std::uint8_t> out;
  std::uint64_t buf = 0;
  int bits = 0;

  void put(std::uint32_t val, int n) {
    buf |= std::uint64_t(val) << bits;
    bits += n;
    while (bits >= 8) {
      out.push_back(static_cast<std::uint8_t>(buf & 0xFFu));
      buf >>= 8;
      bits -= 8;
    }
  }

  void flush_byte() {
    if (bits > 0) {
      out.push_back(static_cast<std::uint8_t>(buf & 0xFFu));
      buf = 0;
      bits = 0;
    }
  }
};

std::uint16_t reverse_bits(std::uint16_t v, int n) noexcept {
  std::uint16_t r = 0;
  for (int i = 0; i < n; ++i) {
    r = static_cast<std::uint16_t>((r << 1) | (v & 1u));
    v >>= 1;
  }
  return r;
}

void build_huffman_15(const std::array<std::uint32_t, 286>& freq, std::array<std::uint8_t, 286>& lengths,
                      std::array<std::uint16_t, 286>& codes) {
  lengths.fill(0);
  codes.fill(0);
  struct Node {
    std::uint64_t w;
    int left, right, sym;
  };
  std::vector<Node> nodes;
  nodes.reserve(572);
  auto cmp = [&](int a, int b) { return nodes[a].w > nodes[b].w; };
  std::priority_queue<int, std::vector<int>, decltype(cmp)> pq(cmp);
  for (int s = 0; s < 286; ++s) {
    if (freq[s] == 0) continue;
    const int idx = int(nodes.size());
    nodes.push_back({freq[s], -1, -1, s});
    pq.push(idx);
  }
  if (pq.size() < 2) {
    const int fallback = freq[0] == 0 ? 0 : 1;
    const int idx = int(nodes.size());
    nodes.push_back({1, -1, -1, fallback});
    pq.push(idx);
  }
  while (pq.size() > 1) {
    const int a = pq.top();
    pq.pop();
    const int b = pq.top();
    pq.pop();
    const int idx = int(nodes.size());
    nodes.push_back({nodes[a].w + nodes[b].w, a, b, -1});
    pq.push(idx);
  }
  std::vector<std::pair<int, int>> stack;
  stack.push_back({pq.top(), 0});
  bool overflow = false;
  while (!stack.empty()) {
    const auto [idx, depth] = stack.back();
    stack.pop_back();
    if (nodes[idx].sym >= 0) {
      const int d = std::max(1, depth);
      if (d > 15) overflow = true;
      lengths[nodes[idx].sym] = static_cast<std::uint8_t>(std::min(15, d));
    } else {
      stack.push_back({nodes[idx].left, depth + 1});
      stack.push_back({nodes[idx].right, depth + 1});
    }
  }
  if (overflow) {
    std::uint32_t kraft = 0;
    for (int s = 0; s < 286; ++s)
      if (lengths[s] > 0) kraft += 1u << (15 - lengths[s]);
    while (kraft > 32768u) {
      int pick = -1;
      for (int s = 0; s < 286; ++s)
        if (lengths[s] > 0 && lengths[s] < 15 && (pick < 0 || lengths[s] > lengths[pick])) pick = s;
      ++lengths[pick];
      kraft -= 1u << (15 - lengths[pick]);
    }
    while (kraft < 32768u) {
      const std::uint32_t slack = 32768u - kraft;
      int pick = -1;
      for (int s = 0; s < 286; ++s) {
        if (lengths[s] <= 1) continue;
        const std::uint32_t add = 1u << (15 - lengths[s]);
        if (add <= slack && (pick < 0 || lengths[s] < lengths[pick])) pick = s;
      }
      if (pick < 0) break;
      kraft += 1u << (15 - lengths[pick]);
      --lengths[pick];
    }
  }
  std::array<std::uint16_t, 16> bl_count{};
  for (int s = 0; s < 286; ++s) ++bl_count[lengths[s]];
  bl_count[0] = 0;
  std::array<std::uint16_t, 16> next_code{};
  std::uint16_t code = 0;
  for (int bits = 1; bits <= 15; ++bits) {
    code = static_cast<std::uint16_t>((code + bl_count[bits - 1]) << 1);
    next_code[bits] = code;
  }
  for (int s = 0; s < 286; ++s) {
    if (lengths[s] > 0) codes[s] = reverse_bits(next_code[lengths[s]]++, lengths[s]);
  }
}

struct LenCode {
  std::uint16_t sym;
  std::uint8_t extra_bits;
  std::uint8_t extra_val;
};

LenCode encode_match_len(int len) noexcept {
  static constexpr int k_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 15, 17, 19, 23, 27,
                                     31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr std::uint8_t k_ebits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                               2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  if (len >= 258) return {285, 0, 0};
  int lo = 0, hi = 27;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (k_base[mid] <= len) lo = mid;
    else hi = mid - 1;
  }
  return {static_cast<std::uint16_t>(257 + lo), k_ebits[lo], static_cast<std::uint8_t>(len - k_base[lo])};
}

struct StripeEncoded {
  std::vector<std::uint8_t> deflate;
  std::uint32_t adler = 1;
  std::size_t raw_bytes = 0;
};

StripeEncoded encode_png_stripe(const std::uint8_t* rgb, int width, int y0, int y1) {
  const std::size_t row_bytes = std::size_t(width) * 3;
  const std::size_t scan_bytes = 1 + row_bytes;
  const std::size_t rows = std::size_t(y1 - y0);
  const std::size_t total_raw = rows * scan_bytes;
  std::vector<std::uint8_t> filt(total_raw);
  std::uint32_t adler = 1;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* src = rgb + std::size_t(y0 + int(r)) * row_bytes;
    std::uint8_t* dst = filt.data() + r * scan_bytes;
    dst[0] = 1;
    dst[1] = src[0];
    dst[2] = src[1];
    dst[3] = src[2];
    for (std::size_t x = 3; x < row_bytes; ++x)
      dst[1 + x] = static_cast<std::uint8_t>(src[x] - src[x - 3]);
    adler = adler32_update(adler, dst, scan_bytes);
  }

  std::vector<std::uint16_t> tokens;
  tokens.reserve(total_raw);
  std::array<std::uint32_t, 286> freq{};
  for (std::size_t i = 0; i < total_raw;) {
    const std::uint8_t b = filt[i];
    tokens.push_back(b);
    ++freq[b];
    ++i;
    std::size_t run = 0;
    while (i + run < total_raw && filt[i + run] == b && run < 258) ++run;
    if (run >= 4) {
      const LenCode lc = encode_match_len(int(run));
      tokens.push_back(static_cast<std::uint16_t>(0x8000u | (run - 3)));
      ++freq[lc.sym];
      i += run;
    }
  }
  freq[256] = 1;

  std::array<std::uint8_t, 286> lengths{};
  std::array<std::uint16_t, 286> codes{};
  build_huffman_15(freq, lengths, codes);

  int hlit_count = 286;
  while (hlit_count > 257 && lengths[hlit_count - 1] == 0) --hlit_count;

  BitWriter bw;
  bw.out.reserve(total_raw / 2 + 1024);
  bw.put(0, 1);
  bw.put(2, 2);
  bw.put(static_cast<std::uint32_t>(hlit_count - 257), 5);
  bw.put(0, 5);
  bw.put(15, 4);
  static constexpr std::uint8_t k_cl_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
  for (int i = 0; i < 19; ++i) bw.put(k_cl_order[i] < 16 ? 4u : 0u, 3);
  for (int s = 0; s < hlit_count; ++s) bw.put(reverse_bits(lengths[s], 4), 4);
  bw.put(reverse_bits(1, 4), 4);

  for (std::uint16_t tok : tokens) {
    if ((tok & 0x8000u) == 0) {
      bw.put(codes[tok], lengths[tok]);
    } else {
      const LenCode lc = encode_match_len(int(tok & 0x7FFFu) + 3);
      bw.put(codes[lc.sym], lengths[lc.sym]);
      if (lc.extra_bits > 0) bw.put(lc.extra_val, lc.extra_bits);
      bw.put(0, 1);
    }
  }
  bw.put(codes[256], lengths[256]);
  bw.put(0, 3);
  bw.flush_byte();
  bw.out.insert(bw.out.end(), {0x00, 0x00, 0xFF, 0xFF});

  if (bw.out.size() >= total_raw + (total_raw / 65535 + 1) * 5) {
    bw.out.clear();
    bw.out.reserve(total_raw + (total_raw / 65535 + 1) * 5);
    for (std::size_t off = 0; off < total_raw;) {
      const std::uint16_t n = static_cast<std::uint16_t>(std::min<std::size_t>(65535, total_raw - off));
      const std::uint16_t inv = static_cast<std::uint16_t>(~n);
      bw.out.push_back(0x00);
      bw.out.push_back(static_cast<std::uint8_t>(n & 0xFFu));
      bw.out.push_back(static_cast<std::uint8_t>(n >> 8));
      bw.out.push_back(static_cast<std::uint8_t>(inv & 0xFFu));
      bw.out.push_back(static_cast<std::uint8_t>(inv >> 8));
      bw.out.insert(bw.out.end(), filt.data() + off, filt.data() + off + n);
      off += n;
    }
  }
  return {std::move(bw.out), adler, total_raw};
}

void push_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

std::uint32_t read_be32(const std::uint8_t* p) noexcept {
  return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

}

std::vector<std::uint8_t> encode_png(const std::uint8_t* rgb, int width, int height, std::string_view metadata_json) {
  if (!rgb || width <= 0 || height <= 0) fail_png("encode_png: invalid RGB frame dimensions");
  const std::size_t raw_bytes = std::size_t(height) * (1 + std::size_t(width) * 3);
  const int hw = std::max(1, int(std::thread::hardware_concurrency()));
  const int stripes = raw_bytes >= (std::size_t(256) << 10) ? std::min({hw, 8, height}) : 1;
  std::vector<StripeEncoded> parts(static_cast<std::size_t>(stripes));
  if (stripes == 1) {
    parts[0] = encode_png_stripe(rgb, width, 0, height);
  } else {
    std::vector<std::future<StripeEncoded>> futs;
    futs.reserve(static_cast<std::size_t>(stripes - 1));
    for (int s = 1; s < stripes; ++s) {
      const int y0 = (height * s) / stripes;
      const int y1 = (height * (s + 1)) / stripes;
      futs.push_back(std::async(std::launch::async, [=] { return encode_png_stripe(rgb, width, y0, y1); }));
    }
    parts[0] = encode_png_stripe(rgb, width, 0, height / stripes);
    for (int s = 1; s < stripes; ++s) parts[static_cast<std::size_t>(s)] = futs[static_cast<std::size_t>(s - 1)].get();
  }

  std::size_t idat_bytes = 2 + 5 + 4;
  std::uint32_t adler = 1;
  for (const StripeEncoded& p : parts) {
    idat_bytes += p.deflate.size();
    adler = adler32_combine(adler, p.adler, p.raw_bytes);
  }
  if (idat_bytes > 0x7FFFFFFFu) fail_png("PNG exceeds 2 GiB IDAT chunk limit");
  if (!metadata_json.empty() && 5 + metadata_json.size() > 0x7FFFFFFFu)
    fail_png("PNG tEXt metadata exceeds 2 GiB chunk limit");
  const std::size_t text_chunk_bytes = metadata_json.empty() ? 0 : (12 + 5 + metadata_json.size());

  std::vector<std::uint8_t> png;
  png.reserve(8 + 25 + text_chunk_bytes + 12 + idat_bytes + 12);
  static constexpr std::uint8_t k_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  png.insert(png.end(), k_sig, k_sig + 8);

  std::uint8_t ihdr[17] = {'I', 'H', 'D', 'R', 0, 0, 0, 0, 0, 0, 0, 0, 8, 2, 0, 0, 0};
  ihdr[4] = static_cast<std::uint8_t>((width >> 24) & 0xFFu);
  ihdr[5] = static_cast<std::uint8_t>((width >> 16) & 0xFFu);
  ihdr[6] = static_cast<std::uint8_t>((width >> 8) & 0xFFu);
  ihdr[7] = static_cast<std::uint8_t>(width & 0xFFu);
  ihdr[8] = static_cast<std::uint8_t>((height >> 24) & 0xFFu);
  ihdr[9] = static_cast<std::uint8_t>((height >> 16) & 0xFFu);
  ihdr[10] = static_cast<std::uint8_t>((height >> 8) & 0xFFu);
  ihdr[11] = static_cast<std::uint8_t>(height & 0xFFu);
  push_be32(png, 13u);
  png.insert(png.end(), ihdr, ihdr + 17);
  push_be32(png, crc32_update(0, ihdr, 17));

  if (!metadata_json.empty()) {
    push_be32(png, static_cast<std::uint32_t>(5 + metadata_json.size()));
    const std::size_t text_type_pos = png.size();
    png.insert(png.end(), {'t', 'E', 'X', 't', 't', 'e', 'l', 'a', 0});
    for (char ch : metadata_json) png.push_back(static_cast<std::uint8_t>(ch));
    push_be32(png, crc32_update(0, png.data() + text_type_pos, png.size() - text_type_pos));
  }

  push_be32(png, static_cast<std::uint32_t>(idat_bytes));
  const std::size_t idat_type_pos = png.size();
  png.insert(png.end(), {'I', 'D', 'A', 'T', 0x78, 0x01});
  for (const StripeEncoded& p : parts) png.insert(png.end(), p.deflate.begin(), p.deflate.end());
  png.insert(png.end(), {0x01, 0x00, 0x00, 0xFF, 0xFF});
  push_be32(png, adler);
  push_be32(png, crc32_update(0, png.data() + idat_type_pos, png.size() - idat_type_pos));

  static constexpr std::uint8_t k_iend[12] = {0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82};
  png.insert(png.end(), k_iend, k_iend + 12);
  return png;
}

void write_png(const std::uint8_t* rgb, int width, int height, const fs::path& path, std::string_view metadata_json) {
  const std::vector<std::uint8_t> png = encode_png(rgb, width, height, metadata_json);
  std::FILE* fp = os::open_file_write(path);
  const bool ok = fp != nullptr && std::fwrite(png.data(), 1, png.size(), fp) == png.size();
  const bool closed = fp == nullptr || std::fclose(fp) == 0;
  if (!ok || !closed) fail_png("cannot write " + parse::utf8_from_path(path));
}

std::optional<std::string> read_png_metadata(const fs::path& png) {
  constexpr std::uint32_t k_max_text_bytes = 4u << 20;
  std::ifstream in(png, std::ios::binary);
  if (!in) fail_png("cannot read " + parse::utf8_from_path(png));
  std::uint8_t sig[8]{};
  in.read(reinterpret_cast<char*>(sig), sizeof(sig));
  if (in.gcount() != 8 || std::memcmp(sig, "\x89PNG\r\n\x1A\n", 8) != 0)
    fail_png(parse::utf8_from_path(png) + " is not a valid PNG");
  while (true) {
    std::uint8_t hdr[8]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (in.gcount() == 0 && in.eof()) break;
    if (in.gcount() != 8) fail_png("truncated PNG chunk header in " + parse::utf8_from_path(png));
    const std::uint32_t len = read_be32(hdr);
    if (len > 0x7FFFFFFFu) fail_png("invalid PNG chunk length in " + parse::utf8_from_path(png));
    if (std::memcmp(hdr + 4, "tEXt", 4) == 0) {
      if (len > k_max_text_bytes) fail_png("PNG tEXt metadata exceeds 4 MiB limit in " + parse::utf8_from_path(png));
      std::vector<std::uint8_t> body(std::size_t(len) + 4);
      in.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size()));
      if (static_cast<std::size_t>(in.gcount()) != body.size())
        fail_png("truncated PNG tEXt chunk in " + parse::utf8_from_path(png));
      const std::uint32_t want_crc = read_be32(body.data() + len);
      const std::uint32_t got_crc = crc32_update(crc32_update(0, hdr + 4, 4), body.data(), len);
      if (got_crc != want_crc) fail_png("corrupt PNG tEXt CRC32 in " + parse::utf8_from_path(png));
      if (len >= 5 && std::memcmp(body.data(), "tela\0", 5) == 0)
        return std::string(body.begin() + 5, body.begin() + len);
      continue;
    }
    if (std::memcmp(hdr + 4, "IEND", 4) == 0) break;
    in.seekg(static_cast<std::streamoff>(len) + 4, std::ios::cur);
    if (!in) fail_png("truncated PNG chunk in " + parse::utf8_from_path(png));
  }
  return std::nullopt;
}

namespace media_detail {

bool probe_png_rgba_dimensions(const fs::path& src, int& width, int& height) {
  std::ifstream in(src, std::ios::binary);
  if (!in) return false;
  std::uint8_t hdr[33]{};
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (in.gcount() < 26) return false;
  if (std::memcmp(hdr, "\x89PNG\r\n\x1A\n", 8) != 0 || std::memcmp(hdr + 12, "IHDR", 4) != 0) return false;
  const std::uint8_t color_type = hdr[25];
  if (color_type != 4 && color_type != 6) return false;
  const std::uint32_t wu = read_be32(hdr + 16);
  const std::uint32_t hu = read_be32(hdr + 20);
  if (wu == 0 || hu == 0 || wu > 0x7FFFFFFFu || hu > 0x7FFFFFFFu) return false;
  width = static_cast<int>(wu);
  height = static_cast<int>(hu);
  return true;
}

}

}
