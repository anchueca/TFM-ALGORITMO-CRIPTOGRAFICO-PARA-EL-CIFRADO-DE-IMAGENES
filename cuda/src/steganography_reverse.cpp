#include "../include/steganography.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libexif/exif-data.h>
#include <libexif/exif-entry.h>
#include <libexif/exif-ifd.h>
#include <libexif/exif-tag.h>
#include <sstream>

static double bits_to_seed(const std::vector<bool> &bits) {
  if (bits.empty())
    return 0.5;
  uint64_t val = 0;
  for (size_t i = 0; i < bits.size() && i < 64; ++i) {
    if (bits[i])
      val |= (1ULL << i);
  }
  double d = (double)val / (double)0xFFFFFFFFFFFFFFFFULL;
  if (d <= 0.0)
    d = 0.123456789;
  if (d >= 1.0)
    d = 0.987654321;
  return d;
}


/**
 * @brief Cosine-Cosine chaotic function (same as used in encryption).
 * Matches the chaotic_functio used in the main encryption pipeline.
 */
static double chaotic_cosine(double x, double r) {
  double t = r + 3.0 * x * x;
  return fabs(cos(M_PI * r * cos(M_PI * t) * t));
}

/**
 * @brief Converts a hex string back to vector<bool>.
 */
static std::vector<bool> hex_to_bits(const std::string &hex_str) {
  if (hex_str.size() % 2 != 0)
    throw std::invalid_argument("Recovery metadata has an odd hex length");

  std::vector<bool> bits;
  for (size_t i = 0; i < hex_str.size(); i += 2) {
    std::string byte_str = hex_str.substr(i, 2);
    size_t parsed = 0;
    uint8_t byte = static_cast<uint8_t>(std::stoul(byte_str, &parsed, 16));
    if (parsed != byte_str.size())
      throw std::invalid_argument("Recovery metadata contains invalid hex");
    for (int j = 0; j < 8; ++j) {
      bits.push_back((byte >> j) & 1);
    }
  }
  return bits;
}

static std::vector<size_t> generate_traversal_positions(
    size_t message_length, size_t image_bytes, const std::vector<bool> &key) {
  if (image_bytes == 0 || message_length == 0)
    return {};

  std::vector<size_t> positions(message_length);
  std::vector<int> jumps(message_length);
  double state = bits_to_seed(key);
  constexpr double map_parameter = 2.5;

  size_t initial_position = 1;
  bool has_nonzero_jump = false;
  for (size_t index = 0; index < message_length; ++index) {
    state = chaotic_cosine(state, map_parameter);
    jumps[index] = static_cast<int>(state * 255.0);
    if (jumps[index] != 0) {
      initial_position = (initial_position * jumps[index]) % image_bytes;
      has_nonzero_jump = true;
    }
  }
  if (!has_nonzero_jump)
    initial_position = 0;

  size_t position = initial_position;
  for (size_t index = 0; index < message_length; ++index) {
    position = (position + static_cast<size_t>(jumps[index]) + 1) % image_bytes;
    positions[index] = position;
  }
  return positions;
}

/**
 * @brief Read recovery information from EXIF metadata in the image file.
 */
static std::vector<bool> read_recovery_metadata(const std::string &input_path) {
  ExifData *exif_data = exif_data_new_from_file(input_path.c_str());
  if (!exif_data) {
    std::cerr << "Warning: Could not read EXIF data from " << input_path
              << "\n";
    return std::vector<bool>();
  }

  std::vector<bool> recovery_bits;
  ExifEntry *entry = exif_content_get_entry(exif_data->ifd[EXIF_IFD_EXIF],
                                            EXIF_TAG_USER_COMMENT);

  if (entry && entry->data) {
    std::string recovery_hex(reinterpret_cast<const char *>(entry->data),
                             entry->size);
    while (!recovery_hex.empty() && recovery_hex.back() == '\0')
      recovery_hex.pop_back();
    const std::string ascii_prefix("ASCII\0\0\0", 8);
    if (recovery_hex.compare(0, ascii_prefix.size(), ascii_prefix) == 0)
      recovery_hex.erase(0, ascii_prefix.size());

    try {
      recovery_bits = hex_to_bits(recovery_hex);
      std::cerr << "Read recovery metadata from EXIF.\n";
    } catch (const std::exception &error) {
      std::cerr << "Warning: Invalid EXIF recovery metadata: " << error.what()
                << "\n";
    }
  } else {
    std::cerr
        << "Warning: UserComment (recovery metadata) not found in EXIF.\n";
  }

  exif_data_unref(exif_data);
  return recovery_bits;
}

std::vector<bool> extract_message_caos(cv::Mat &image,
                                       const std::vector<bool> &recovery_info,
                                       const std::vector<bool> &key) {
  const size_t message_length = recovery_info.size();
  size_t M = image.total() * image.elemSize();

  if (M == 0 || message_length == 0)
    return std::vector<bool>();

  const std::vector<size_t> positions =
      generate_traversal_positions(message_length, M, key);
  std::vector<bool> message(message_length);

  cv::Mat flat;
  if (image.isContinuous()) {
    flat = image;
  } else {
    flat = image.clone();
  }
  uint8_t *data = flat.ptr<uint8_t>(0);

  // 4. Extraction and restoration of original image
  for (size_t n = 0; n < message_length; n++) {
    const size_t position = positions[n];
    uint8_t byte_val = data[position];
    bool current_lsb = byte_val & 1;

    // The hidden bit is the LSB of the modified image
    message[n] = current_lsb;

    // Restore original LSB: original = current ^ recovery
    bool original_lsb = current_lsb ^ recovery_info[n];
    data[position] = (byte_val & 0xFE) | (original_lsb ? 1 : 0);
  }

  if (!image.isContinuous()) {
    flat.copyTo(image);
  }

  return message;
}

std::vector<bool> extract_message_caos_from_image(
    const cv::Mat &image, const std::vector<bool> &key,
    size_t message_length) {
  const size_t image_bytes = image.total() * image.elemSize();
  if (image_bytes == 0 || message_length == 0)
    return {};

  const std::vector<size_t> positions =
      generate_traversal_positions(message_length, image_bytes, key);
  cv::Mat flat = image.isContinuous() ? image : image.clone();
  const uint8_t *data = flat.ptr<uint8_t>(0);

  std::vector<bool> message(message_length);
  for (size_t index = 0; index < message_length; ++index)
    message[index] = data[positions[index]] & 1;
  return message;
}

/**
 * @brief Wrapper function that reads recovery info from EXIF and extracts
 * message.
 */
std::vector<bool>
extract_message_caos_with_exif(cv::Mat &image, const std::vector<bool> &key,
                               const std::string &input_path,
                               size_t expected_message_length) {
  // Read recovery information from EXIF metadata
  std::vector<bool> recovery_info = read_recovery_metadata(input_path);

  if (recovery_info.empty()) {
    std::cerr << "Warning: No usable recovery metadata found in EXIF.\n";
    return std::vector<bool>();
  }

  if (recovery_info.size() != expected_message_length) {
    std::cerr << "Warning: EXIF recovery data has " << recovery_info.size()
              << " bits; expected " << expected_message_length << ".\n";
    return std::vector<bool>();
  }

  // Extract the message using standard function
  return extract_message_caos(image, recovery_info, key);
}
