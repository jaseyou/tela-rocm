#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace tela::vae {

class ImageDecoder {
 public:
  static bool is_image_vae_file(const std::filesystem::path& path);
  static std::size_t host_bytes(const std::filesystem::path& checkpoint);
  static std::size_t scratch_bytes(const std::filesystem::path& checkpoint, int h_lat, int w_lat,
                                   std::size_t vram_budget = 0);
  static std::unique_ptr<ImageDecoder> load(const std::filesystem::path& checkpoint, int threads = 0,
                                            const std::atomic<bool>* cancel = nullptr,
                                            const std::filesystem::path& spill_dir = {});
  ~ImageDecoder();
  ImageDecoder(const ImageDecoder&) = delete;
  ImageDecoder& operator=(const ImageDecoder&) = delete;

  int num_layers() const;
  int dim() const;
  std::size_t host_bytes() const noexcept;

  void set_vram_budget(std::size_t bytes);
  void release_gpu() const noexcept;
  std::size_t scratch_bytes(int h_lat, int w_lat) const;

  std::vector<std::uint8_t> decode(const float* latent, int h_lat, int w_lat,
                                   void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit ImageDecoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
