/**
 * @file aux.cu
 * @brief Helper implementations for image stacking, unstacking and password
 * derivation.
 */

#include "../include/aux.cuh"

// Generate SHA3-512-derived bytes (implementation; see header for API)
// Generate hash from string (calls buffer version)
// Generate hash from buffer (implementation)
__host__ std::vector<unsigned char>
generate_hash(const unsigned char *input, size_t input_len, size_t length) {
  thread_local static EVP_MD_CTX *ctx = nullptr;
  if (ctx == nullptr) {
    ctx = EVP_MD_CTX_new();
    if (ctx == nullptr) {
      throw std::runtime_error("Error: Failed to create OpenSSL EVP context");
    }
  } else {
    EVP_MD_CTX_reset(ctx);
  }

  // 2. Initialize digest for SHAKE256
  if (EVP_DigestInit_ex(ctx, EVP_shake256(), nullptr) != 1) {
    throw std::runtime_error("Error: Failed to initialize SHAKE256");
  }

  // 3. Absorb (Feed data)
  if (EVP_DigestUpdate(ctx, input, input_len) != 1) {
    throw std::runtime_error("Error: Failed to update digest");
  }

  // 4. Prepare output vector of requested size (length)
  std::vector<unsigned char> output(length);

  // 5. Squeeze (Extract data)
  if (EVP_DigestFinalXOF(ctx, output.data(), length) != 1) {
    throw std::runtime_error("Error: Failed to extract hash (FinalXOF)");
  }

  return output;
}

// Generate hash from string (calls buffer version)
__host__ std::vector<unsigned char> generate_hash(const std::string &input,
                                                  size_t length) {
  return generate_hash(reinterpret_cast<const unsigned char *>(input.data()),
                       input.size(), length);
}

// Helper to check if a string is binary
bool is_binary_string(const std::string &s) {
  if (s.empty())
    return false;
  for (char c : s) {
    if (c != '0' && c != '1')
      return false;
  }
  return true;
}

// Helper to convert bitstring to bytes
std::vector<unsigned char> bitstring_to_bytes(const std::string &bits) {
  std::vector<unsigned char> bytes;
  for (size_t i = 0; i < bits.length(); i += 8) {
    unsigned char byte = 0;
    for (size_t j = 0; j < 8 && (i + j) < bits.length(); ++j) {
      if (bits[i + j] == '1') {
        byte |= (1 << (7 - j));
      }
    }
    bytes.push_back(byte);
  }
  return bytes;
}

// Calculate password segments from a master password (implementation)
__host__ std::vector<std::vector<unsigned char>>
calculate_password(const std::string &input, Image_dimensions img_dimensions,
                   bool verbose, bool use_raw_key) {
  // Required lengths
  // Fixed to 1 as we only need one set of chaotic values for block
  // permutations.
  const size_t num_blocks_permutations = 1;

  int bytes_for_columns = img_dimensions.cols * 2;
  int bytes_for_blocks = num_blocks_permutations * 4;

  // Keep the key-derived seed and parameter arrays aligned with the CML grid.
  const size_t numBlocks = calculate_cml_blocks(img_dimensions.cols);
  // bytes_for_blocks contributes one seed to password_segments[1], so the
  // flow segment supplies only the remaining cols + numBlocks - 1 values.
  int bytes_for_flow = (img_dimensions.cols + numBlocks - 1) * 4;

  // Total length
  int bytes_for_stego = 8; // 64 bits for stego seed
  int bytes_for_r_params =
      (img_dimensions.cols + numBlocks) * 4; // per-seed chaotic r
  int length_bytes = bytes_for_columns + bytes_for_blocks + bytes_for_flow +
                     bytes_for_r_params + bytes_for_stego;

  if (verbose)
    std::cout << "[DEBUG] Key Requirements:" << std::endl
              << "  Columns bytes: " << bytes_for_columns << std::endl
              << "  Blocks bytes:  " << bytes_for_blocks << std::endl
              << "  Flow bytes:    " << bytes_for_flow << std::endl
              << "  R params bytes:" << bytes_for_r_params << std::endl
              << "  Stego bytes:   " << bytes_for_stego << std::endl
              << "  Total bytes:   " << length_bytes << " (" << length_bytes * 8
              << " bits)" << std::endl;

  std::vector<unsigned char> password;

  // Use raw bitstring if explicitly requested
  if (use_raw_key) {
    if (input.length() != (size_t)length_bytes * 8) {
      throw std::runtime_error(
          "Error: Raw bitstring length does not match requirements. Expected " +
          std::to_string(length_bytes * 8) + " bits.");
    }
    if (verbose)
      std::cout
          << "[INFO] Raw bitstring key used as requested. Skipping SHAKE256."
          << std::endl;
    password = bitstring_to_bytes(input);
  } else {
    password = generate_hash(input, length_bytes);
  }

  std::vector<std::vector<unsigned char>> password_segments(4);

  // construct segments (all sizes in bytes)
  password_segments[0].assign(password.begin(),
                              password.begin() + bytes_for_columns); // Columns
  password_segments[1].assign(password.begin() + bytes_for_columns,
                              password.begin() + bytes_for_columns +
                                  bytes_for_blocks +
                                  bytes_for_flow); // Blocks and flow
  password_segments[2].assign(
      password.begin() + bytes_for_columns + bytes_for_blocks + bytes_for_flow,
      password.begin() + bytes_for_columns + bytes_for_blocks + bytes_for_flow +
          bytes_for_r_params); // R params
  password_segments[3].assign(password.begin() + bytes_for_columns +
                                  bytes_for_blocks + bytes_for_flow +
                                  bytes_for_r_params,
                              password.end()); // Steganography
  return password_segments;
}

cv::Mat unstack_channels(const cv::Mat &image, bool verbose) {
  if (image.channels() != 3) {
    return image.clone();
  }
  if (verbose)
    std::cout << "[INFO] 3-Channel image detected. Unstacking..." << std::endl;

  int h = image.rows;
  int w = image.cols;
  cv::Mat processed_image(h, w * 3, CV_8UC1);

  for (int r = 0; r < h; ++r) {
    const uchar *src_row = image.ptr<uchar>(r);
    uchar *dst_row = processed_image.ptr<uchar>(r);
    uchar *dst_b = dst_row;
    uchar *dst_g = dst_row + w;
    uchar *dst_r = dst_row + 2 * w;

    for (int c = 0; c < w; ++c) {
      dst_b[c] = src_row[c * 3 + 0];
      dst_g[c] = src_row[c * 3 + 1];
      dst_r[c] = src_row[c * 3 + 2];
    }
  }
  return processed_image;
}

void stack_channels(cv::Mat &image, const cv::Mat &processed_image,
                    bool is_color, bool verbose) {
  if (is_color) {
    if (verbose)
      std::cout << "[INFO] Restacking channels back to RGB..." << std::endl;

    int w = processed_image.cols / 3;
    int h = processed_image.rows;
    image.create(h, w, CV_8UC3);

    for (int r = 0; r < h; ++r) {
      const uchar *src_row = processed_image.ptr<uchar>(r);
      const uchar *src_b = src_row;
      const uchar *src_g = src_row + w;
      const uchar *src_r = src_row + 2 * w;
      uchar *dst_row = image.ptr<uchar>(r);

      for (int c = 0; c < w; ++c) {
        dst_row[c * 3 + 0] = src_b[c];
        dst_row[c * 3 + 1] = src_g[c];
        dst_row[c * 3 + 2] = src_r[c];
      }
    }
  } else {
    image = processed_image;
  }
}

// Dummy kernel for warmup
__global__ void warmup_kernel() { return; }

void warmup_gpu() {
  cudaFree(0); // Initialize context
  warmup_kernel<<<1, 1>>>();
  cudaDeviceSynchronize();
}

std::vector<unsigned short> calculate_image_hash(const cv::Mat &image,
                                                 size_t length) {
  cv::Mat temp = image.isContinuous() ? image : image.clone();
  std::vector<unsigned char> h =
      generate_hash(temp.data, temp.total() * temp.elemSize(), length);
  std::vector<unsigned short> hashes;
  hashes.reserve((h.size() + 1) / 2);
  for (size_t i = 0; i < h.size(); i += 2) {
    unsigned short value = static_cast<unsigned short>(h[i]) << 8;
    if (i + 1 < h.size())
      value |= h[i + 1];
    hashes.push_back(value);
  }
  return hashes;
}

#include "../include/steganography.hpp"

static std::vector<bool>
bytes_to_bits(const std::vector<unsigned char> &bytes) {
  std::vector<bool> bits;
  bits.reserve(bytes.size() * 8);
  for (unsigned char b : bytes) {
    for (int i = 0; i < 8; ++i) {
      bits.push_back((b >> i) & 1);
    }
  }
  return bits;
}

static std::vector<bool> hex_to_bits_local(const std::string &hex_str) {
  if (hex_str.size() % 2 != 0)
    throw std::invalid_argument("Recovery hex must contain complete bytes");

  std::vector<bool> bits;
  for (size_t i = 0; i < hex_str.size(); i += 2) {
    std::string byte_str = hex_str.substr(i, 2);
    size_t parsed = 0;
    uint8_t byte = static_cast<uint8_t>(std::stoul(byte_str, &parsed, 16));
    if (parsed != byte_str.size())
      throw std::invalid_argument("Recovery hex contains a non-hex character");
    for (int j = 0; j < 8; ++j) {
      bits.push_back((byte >> j) & 1);
    }
  }
  return bits;
}

std::vector<unsigned short>
extract_message_caos(cv::Mat &image,
                    const std::vector<unsigned char> &stego_key,
                    const std::string &input_path,
                    const std::string &exif_hex) {
  const size_t expected_bits = calculate_cml_blocks(image.cols) * 16;
  std::vector<bool> key_bits = bytes_to_bits(stego_key);
  std::vector<bool> msg_bits;

  if (!exif_hex.empty()) {
    std::vector<bool> recovery_bits = hex_to_bits_local(exif_hex);
    if (recovery_bits.size() != expected_bits) {
      throw std::invalid_argument(
          "Recovery hex length does not match the expected hash length");
    }
    msg_bits = extract_message_caos(image, recovery_bits, key_bits);
  } else {
    msg_bits = extract_message_caos_with_exif(
        image, key_bits, input_path, expected_bits);
    if (msg_bits.empty()) {
      std::cerr << "[WARNING] Recovery EXIF is unavailable or invalid; "
                   "extracting hash bits directly from image LSBs. The "
                   "original ciphertext LSBs cannot be restored, so exact "
                   "decryption is not guaranteed.\n";
      msg_bits = extract_message_caos_from_image(image, key_bits, expected_bits);
    }
  }

  if (msg_bits.size() != expected_bits)
    throw std::runtime_error("Failed to extract the expected image hash length");

  std::vector<unsigned short> hashes;
  hashes.reserve(msg_bits.size() / 16);
  for (size_t offset = 0; offset + 16 <= msg_bits.size(); offset += 16) {
    unsigned short hash = 0;
    for (size_t i = 0; i < 16; ++i) {
      if (msg_bits[offset + i])
        hash |= static_cast<unsigned short>(1u << i);
    }
    hashes.push_back(hash);
  }
  return hashes;
}

void embed_message_caos(cv::Mat &image,
                        const std::vector<unsigned short> &image_hash,
                        const std::vector<unsigned char> &stego_key,
                        const std::string &output_path) {
  std::vector<bool> key_bits = bytes_to_bits(stego_key);
  std::vector<bool> msg_bits(image_hash.size() * 16);
  for (size_t hash_index = 0; hash_index < image_hash.size(); ++hash_index) {
    for (size_t bit = 0; bit < 16; ++bit) {
      msg_bits[hash_index * 16 + bit] = (image_hash[hash_index] >> bit) & 1;
    }
  }
  embed_message_caos_with_exif(image, msg_bits, key_bits, output_path);
}

cv::Mat padImageToSquare(const cv::Mat &input, int blockSize,
                         int original_channels) {
  if (input.cols > 65535 || input.rows > 65535) {
    throw std::runtime_error("Dimensiones exceden el límite de 16 bits.");
  }

  uint16_t W = static_cast<uint16_t>(input.cols);
  uint16_t H = static_cast<uint16_t>(input.rows);
  int channels = input.channels();

  size_t totalPixelsOriginal = input.total();
  int bytesNeeded =
      5; // 2 bytes for W + 2 bytes for H + 1 byte for original_channels
  int minS = std::ceil(std::sqrt(totalPixelsOriginal + bytesNeeded));
  int S = ((minS + blockSize - 1) / blockSize) * blockSize;

  cv::Mat squared(S, S, input.type());
  size_t totalBytes = (size_t)S * S * channels;
  size_t copyBytes = totalPixelsOriginal * channels;

  // Direct memory copy of image bytes without OpenCV reshape overhead
  std::memcpy(squared.data, input.data, copyBytes);
  // Zero-fill only the remaining padding bytes (avoid full-matrix memset
  // zeroing)
  if (totalBytes > copyBytes) {
    std::memset(squared.data + copyBytes, 0, totalBytes - copyBytes);
  }

  uchar *dataPtr = squared.data;
  dataPtr[totalBytes - 5] = (W & 0xFF);        // W Low
  dataPtr[totalBytes - 4] = ((W >> 8) & 0xFF); // W High
  dataPtr[totalBytes - 3] = (H & 0xFF);        // H Low
  dataPtr[totalBytes - 2] = ((H >> 8) & 0xFF); // H High
  // Color byte: 1 = color, 0 = grayscale
  dataPtr[totalBytes - 1] = (original_channels == 3) ? 1 : 0;

  return squared;
}

cv::Mat unpadFromSquare(const cv::Mat &squared, int *out_original_channels) {
  int channels = squared.channels();
  uchar *dataPtr = squared.data;
  size_t lastByteIdx = (size_t)squared.total() * channels;

  uint16_t W = dataPtr[lastByteIdx - 5] |
               (static_cast<uint16_t>(dataPtr[lastByteIdx - 4]) << 8);
  uint16_t H = dataPtr[lastByteIdx - 3] |
               (static_cast<uint16_t>(dataPtr[lastByteIdx - 2]) << 8);
  // Color byte: 1 = color, 0 = grayscale
  uchar is_color_flag = dataPtr[lastByteIdx - 1];
  int original_channels = (is_color_flag == 1) ? 3 : 1;

  // Validation: Check for corrupted metadata (common sign of decryption
  // failure)
  size_t required_pixels = (size_t)W * H;
  if (required_pixels == 0 || required_pixels > squared.total() || W == 0 ||
      H == 0) {
    throw std::runtime_error(
        "Decryption failed: Recovered image dimensions (" + std::to_string(W) +
        "x" + std::to_string(H) +
        ") are invalid or exceed buffer size. Metadata might be corrupted.");
  }

  if (out_original_channels != nullptr) {
    *out_original_channels = original_channels;
  }

  cv::Mat output(H, W, squared.type());
  std::memcpy(output.data, squared.data, required_pixels * channels);

  return output;
}