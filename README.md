# Cryptographic Algorithm for Image Encryption

This repository contains the source code of a GPU-accelerated image cipher based on chaotic maps and cellular automata.

## Project overview

The encryption pipeline combines:

- a cosine-cosine chaotic map as the default generator for diffusion and permutation
- a coupled map lattice (CML) to generate the keystream
- elementary cellular automata to build permutation patterns
- CUDA kernels to perform the heavy computation in parallel
- steganographic embedding to recover an integrity hash used during decryption

The implementation is organized as follows:

- `cuda/src/` : CUDA/C++ implementation and CLI entry point
- `cuda/include/` : headers and public declarations
- `python/` : scripts for analysis, plots, and statistical validation
- `repositorio/` : sample image datasets for testing

---

## Current behavior and important implementation details

### 1. Per-block hash design

The integrity hash is no longer a single 16-bit value repeated across the image. The current implementation stores one hash value per CML block.

- `EncryptionParams.image_hash` is a vector of `unsigned short`
- the hash is generated with a XOF (SHAKE256), producing `2 * num_blocks` bytes
- those bytes are split into 16-bit words, one per block
- the vector is embedded and recovered block-by-block in the steganography layer

This matches the actual CML block structure and avoids reusing the same hash in every block.

### 2. CML block count formula

The number of blocks used by the CML is tied to the padded image width, following the same formula used in CUDA:

```cpp
const size_t effective_threads = MAX_THREADS - 1;
return (columns + effective_threads - 1) / effective_threads;
```

With `MAX_THREADS = 64`, the effective block width is `63`, so the number of CML blocks is:

```text
numBlocks = ceil(cols / 63)
```

This is the value used when generating or recovering the per-block hashes.

### 3. CLI contract

The command-line interface keeps a fixed argument order. The main entry point expects the following arguments after the executable path and password:

```bash
./bin/cipher.out <InputPath> <OutputPath> <Password> <Rounds> <Verbose(0/1)> <Mode(1=Enc/0=Dec)> <BlockSize> <AutoSteps> <TransLen>
```

The program is designed to receive the exact argument count expected by the project; the order must be preserved.

---

## Build and execution

### Build the CUDA project

From the repository root:

```bash
make MODE=normal -j$(nproc)
```

Debug build:

```bash
make MODE=debug -j$(nproc)
```

### Batch validation on all repository images

The repo includes a full batch runner:

```bash
./compile_and_execute.bash [rounds] [precision] [profile]
```

Example:

```bash
./compile_and_execute.bash 3 float 0
```

This script:

- builds the project if necessary
- scans every image under `repositorio/`
- encrypts each image and stores the result under `cuda/bin/results/...`
- decrypts each encrypted image back to verify the pipeline
- reports the number of processed files and failures

This preserves the original single-image flow while extending it to all images in the dataset.

### Example encryption / decryption flow

```bash
./cuda/bin/cipher.out ./repositorio/set3/lena3.jpg ./cuda/bin/salida.tif password 3 1 1 8 20 10
./cuda/bin/cipher.out ./cuda/bin/salida.tif ./cuda/bin/salidaC.tif password 3 0 0 8 20 10
```

---

## Chaotic model default

The default model used across the python analysis tooling is the cosine-cosine map. The project keeps compatibility with older names and aliases, but the canonical default is now:

```text
cosine-cosine
```

This is the model exposed by the Python chaos selector and the plotting scripts when no explicit map is passed.

---

## Python analysis tools

The Python folder contains scripts for chaotic analysis, CML study, and statistical validation.

The repository-level launcher executes all of them in headless mode without modifying the originals:

```bash
cd python
./run_all.sh --help
```

Useful examples:

```bash
./run_all.sh --only bifurcacion,lyapunov
./run_all.sh --stats ./repositorio/set3/lena3.jpg
./run_all.sh --output-dir ./python/results
```

This launcher:

- sets `MPLBACKEND=Agg` for non-interactive execution
- runs all configured analyses or only a selected subset
- records logs under the output directory
- keeps the original `run.sh` scripts unchanged

---

## Security and performance notes

- The CML keystream generation is deterministic for a given password and configuration.
- The per-block hash prevents a single global hash from being reused across every block.
- The pipeline is optimized for CUDA execution, while the Python tools focus on mathematical analysis and validation.
- The project relies on OpenCV, CUDA, and the project toolchain described by the Makefile.

---

## Repository notes

- `compile_and_execute.bash` is the project batch validation entry point for the CUDA pipeline.
- `python/run_all.sh` is the project batch entry point for the Python analysis suite.
- `Chaos_Generator.py` centralizes the chaos-map selection and supports aliases while defaulting to the cosine-cosine map.

If you want to extend the cipher, keep the current CLI contract intact and validate both the encrypt and decrypt paths with the repository images before merging changes.

Binary: `cuda/bin/cipher.out`

**Requirements:**
- CUDA Toolkit with `nvcc`
- `g++-12` (configured in Makefile)
- OpenCV (image I/O)
- OpenSSL (SHA-512 hashing)
- libexif (EXIF metadata for steganography)

---

## CLI Usage

```
./bin/cipher.out <InputPath> <OutputPath|SHOW|STDOUT> <Password> <Rounds> <Mode(1=Enc/0=Dec)> <BlockSize> <AutoSteps> <TransLen> <chaosParam> <Verbose(0/1)>
```

**Arguments:**

| Argument | Description | Example |
|----------|-------------|---------|
| `InputPath` | Input image or `STDIN` | `input.jpg` |
| `OutputPath` | Output file, `SHOW`, or `STDOUT` | `output.tif` |
| `Password` | Encryption/decryption key | `mypassword` |
| `Rounds` | Confusion-diffusion rounds (1-10) | `3` |
| `Mode` | `1` = encrypt, `0` = decrypt | `1` |
| `BlockSize` | Block permutation size (8, 16, 32) | `8` |
| `AutoSteps` | CA evolution steps (20-100) | `20` |
| `TransLen` | CML transition length (10-50) | `10` |
| `chaosParam` | Chaos parameter r (2.0-3.0) | `2.5` |
| `Verbose` | Enable logging (`1`) or silent (`0`) | `1` |

**Example - Encrypt:**

```bash
./bin/cipher.out input.jpg encrypted.tif password 3 1 8 20 10 2.5 1
```

**Example - Decrypt:**

```bash
./bin/cipher.out encrypted.tif decrypted.jpg password 3 0 8 20 10 2.5 1
```

**Example - Streaming (STDIN/STDOUT):**

```bash
cat input.jpg | ./bin/cipher.out STDIN STDOUT password 3 1 8 20 10 2.5 0 > encrypted.tif
```

---

## Performance Optimizations

- **Constant Memory**: Block permutation tables stored in GPU `__constant__` memory
- **Warm-up**: Dummy `cudaFree(0)` absorbs CUDA context initialization (~200ms overhead)
- **Double Buffering**: Zero-copy buffer swapping via pointer exchange
- **Optimal Thread Configuration**: Dynamic thread/block sizing based on image dimensions
- **Timing Accuracy**: Reports actual algorithm time to `stderr` (excludes startup)

---

## Steganography Module

Chaos-based LSB steganography with lossless recovery:

### Features

- **Same Chaotic Function**: Uses cosine-cosine map consistent with encryption
- **LSB Embedding**: Hides hash bits at chaotic positions
- **EXIF Recovery**: Original LSBs stored in EXIF `UserComment` tag (0x8298)
- **Deterministic**: Reproducible positions from password-derived key

### API

```cpp
#include "steganography.hpp"

// Embed with EXIF storage
embed_message_caos(image, hash_value, key_bits, "output.jpg");

// Extract with EXIF recovery
unsigned short hash = extract_message_caos(image, key_bits, "input.jpg", exif_data);
```

---

## Cryptographic Analysis

Standard metrics for evaluating cipher security:

| Metric | Description | Ideal Value |
|--------|-------------|-------------|
| **NPCR** | Pixel change rate (1-bit change) | ≈99.6% |
| **UACI** | Average intensity change | ≈33.4% |
| **Correlation** | Adjacent pixel correlation | ≈0 |
| **Entropy** | Information entropy (8-bit) | ≈8.0 |
| **Chi-Square** | Distribution uniformity | Low p-value |

**Quick Test:**

```bash
# Encrypt with two slightly different keys
./cuda/bin/cipher.out input.jpg ct1.tif password 3 1 8 20 10 2.5 0
./cuda/bin/cipher.out input.jpg ct2.tif password_alt 3 1 8 20 10 2.5 0

python3 - <<'PY'
import cv2, numpy as np
a = cv2.imread('ct1.tif', cv2.IMREAD_UNCHANGED)
b = cv2.imread('ct2.tif', cv2.IMREAD_UNCHANGED)
M, N, C = a.shape if a.ndim==3 else (*a.shape, 1)
NPCR = 100.0 * np.sum(a != b) / (M * N * C)
UACI = 100.0 * np.sum(np.abs(a.astype(np.int32) - b)) / (255.0 * M * N * C)
print(f'NPCR: {NPCR:.4f}%  UACI: {UACI:.4f}%')
PY
```

---

## Notes

- **GPU Required**: NVIDIA GPU with compatible CUDA drivers
- **Parameter Consistency**: Encryption and decryption MUST use identical parameters
- **Lossless Format**: Use `.tif` or `.png` for encrypted output to avoid compression artifacts
