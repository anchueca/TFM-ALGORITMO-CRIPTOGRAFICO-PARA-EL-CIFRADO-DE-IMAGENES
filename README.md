# Cryptographic Algorithm for Image Encryption

This repository contains the source code of a GPU-accelerated image cipher based on chaotic maps and cellular automata.

## Project overview

The encryption pipeline combines:

- a cosine-cosine chaotic map as the default generator for diffusion and permutation
- a coupled map lattice (CML) to generate the keystream
- elementary cellular automata to build permutation patterns
- CUDA kernels to perform the heavy computation in parallel
- steganographic embedding of image-derived state used to initialize decryption

The implementation is organized as follows:

- `cuda/src/` : CUDA/C++ implementation and CLI entry point
- `cuda/include/` : headers and public declarations
- `python/` : scripts for analysis, plots, and statistical validation
- `repositorio/` : sample image datasets for testing

---

## Current behavior and important implementation details

### 1. Per-block image-derived CA state

SHAKE256 derives a 16-bit image-dependent CA state for each CML block. These values initialize the auxiliary CA sites and are embedded in the ciphertext raster for recovery; they are not an authentication tag and are not recomputed to verify the decrypted image.

- `EncryptionParams.image_hash` is a vector of `unsigned short`
- the hash is generated with a XOF (SHAKE256), producing `2 * num_blocks` bytes
- those bytes are split into 16-bit words, one per block
- the vector is embedded and recovered block-by-block in the steganography layer

The CA key segment contains one 16-bit state per processed column. The global CA permutation sorts these `W` 16-bit states, with original index as a deterministic tie-breaker.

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

Each CUDA block has 64 threads: 63 active CML sites and one auxiliary site. This is the value used when generating or recovering the per-block CA states.

After the configured transition evolution, the implementation applies global mean-field mixing to auxiliary CML seeds. It applies the same mixing after every diffusion-round keystream evolution. The configured transition length is used for the initial evolution and all rounds.

### 3. CLI contract

The command-line interface keeps a fixed argument order:

```bash
./cuda/bin/cipher.out <InputPath> <OutputPath> <Password> <Rounds> <Mode(1=Enc/0=Dec)> <BlockSize> <TransLen> <Verbose(0/1)> <Bitstring(0/1)> [RecoveryHex]
```

The program accepts 9 required arguments after the executable and one optional `RecoveryHex` argument. Preserve this order. `Bitstring=1` requires a raw key of the exact image-dependent length; `Bitstring=0` expands the password with SHAKE256.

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
- decrypts each encrypted image and reports command failures
- reports the number of processed files and failures

The batch runner checks command success, not byte-for-byte recovery. For a quick CUDA round-trip check and the article's core metrics, run:

```bash
.env/bin/python python/stats.py --images ./repositorio/set3/lena3.tif \
  --warmups 0 --repeats 1 --diff-trials 1 --key-flips 1
```

This preserves the original single-image flow while extending it to all images in the dataset.

### Example encryption / decryption flow

```bash
./cuda/bin/cipher.out ./repositorio/set3/lena3.jpg ./cuda/bin/salida.tif password 3 1 8 10 1 0
# Capture the Recovery hex printed during encryption, then pass it to decryption.
RECOVERY_HEX='<hex printed by encryption>'
./cuda/bin/cipher.out ./cuda/bin/salida.tif ./cuda/bin/salidaC.tif password 3 0 8 10 1 0 "$RECOVERY_HEX"
```

---

---

## Python analysis tools

The only Python evaluation script is [`python/stats.py`](python/stats.py). It
reproduces the tests reported in the article; see [`python/README.md`](python/README.md)
for dependencies and usage.

```bash
.env/bin/python python/stats.py
```

For a quick single-image validation:

```bash
.env/bin/python python/stats.py --images repositorio/set3/lena3.tif \
  --warmups 0 --repeats 1 --diff-trials 1 --key-flips 1
```

The statistical and differential metrics are empirical diagnostics, not proofs
of cryptographic security.

---

## Security and performance notes

- The CML keystream generation is deterministic for a given password and configuration.
- The per-block image-derived CA state gives each CML block its own initial auxiliary state.
- The pipeline is optimized for CUDA execution; Python runs only the article evaluation protocol.
- The project relies on OpenCV, CUDA, and the project toolchain described by the Makefile.

---

## Repository notes

- `compile_and_execute.bash` is the project batch validation entry point for the CUDA pipeline.
- `python/stats.py` is the single entry point for the article's Python evaluation.

If you want to extend the cipher, keep the current CLI contract intact and validate both the encrypt and decrypt paths with the repository images before merging changes.

Binary: `cuda/bin/cipher.out`

**Requirements:**
- CUDA Toolkit with `nvcc`
- `g++-14` (configured in Makefile)
- OpenCV (image I/O)
- OpenSSL (SHAKE256 key and image hashing)
- libexif (EXIF metadata for steganography)

---

## CLI Usage

```
./cuda/bin/cipher.out <InputPath> <OutputPath|SHOW|STDOUT> <Password> <Rounds> <Mode(1=Enc/0=Dec)> <BlockSize> <TransLen> <Verbose(0/1)> <Bitstring(0/1)> [RecoveryHex]
```

**Arguments:**

| Argument | Description | Example |
|----------|-------------|---------|
| `InputPath` | Input image or `STDIN` | `input.jpg` |
| `OutputPath` | Output file, `SHOW`, or `STDOUT` | `output.tif` |
| `Password` | Encryption/decryption key | `mypassword` |
| `Rounds` | Number of confusion-diffusion rounds | `3` |
| `Mode` | `1` = encrypt, `0` = decrypt | `1` |
| `BlockSize` | Square block size used for local permutation | `8` |
| `TransLen` | CML transition length, applied at initialization and each round | `10` |
| `Verbose` | Enable logging (`1`) or silent (`0`) | `1` |
| `Bitstring` | `1` for an exact-length raw key; `0` for a password expanded with SHAKE256 | `0` |
| `RecoveryHex` | Recovery bits printed during encryption; pass them to decryption for exact restoration | optional |

**Example - Encrypt:**

```bash
./cuda/bin/cipher.out input.jpg encrypted.tif password 3 1 8 10 1 0
```

**Example - Decrypt:**

```bash
./cuda/bin/cipher.out encrypted.tif decrypted.jpg password 3 0 8 10 1 0 <RecoveryHex>
```

**Example - Streaming (STDIN/STDOUT):**

```bash
cat input.jpg | ./cuda/bin/cipher.out STDIN STDOUT password 3 1 8 10 0 0 > encrypted.tif
```

---

## Implementation Notes

- **Stable argsort**: Equal keys are ordered by their original index.
- **Warm-up**: Dummy `cudaFree(0)` absorbs CUDA context initialization (~200ms overhead)
- **Double Buffering**: Zero-copy buffer swapping via pointer exchange
- **CML layout**: 64 CUDA threads per block, with 63 active sites and one auxiliary site
- **Timing Accuracy**: Reports actual algorithm time to `stderr` (excludes startup)

---

## Steganography Module

### Hash embedding

Before encryption, the program computes a SHAKE256 digest of the padded,
single-channel image. Its output length is twice the number of CML blocks;
each consecutive pair of bytes becomes one 16-bit initial value for a CML
block. During postprocessing, those values are serialized least-significant
bit first and embedded in the least significant bits (LSBs) of image bytes.
The embedding positions are generated deterministically from the fourth
password segment and the cosine-cosine map (`r = 2.5`). Positions are unique:
when a jump lands on an already selected byte, cyclic forward probing selects
the next unused byte. Embedding fails if the message cannot fit in the image.

For each replaced LSB, the embedding routine also produces a recovery bit
(`original LSB XOR embedded bit`). The extraction routine reads the hidden
bits and uses these recovery bits to restore the encrypted image's original
LSBs. The recovered 16-bit values are then supplied to the CML during
decryption.

Recovery metadata handling is incomplete in the current implementation:
`embed_message_caos_with_exif` prepares and serializes an EXIF `UserComment`
payload, but does not write it into the output image. Decryption can instead
receive the recovery bits as hexadecimal input; without them, it attempts to
read them from EXIF metadata and then falls back to extracting LSBs without
restoring their original values. Preserve and supply the printed `RecoveryHex`
for exact decryption. The embedded image-derived state initializes the CML; it
is not an authentication tag, and the program does not verify image integrity.

### Features

- **LSB embedding**: Hides the per-block image-derived state at positions generated by
  the cosine-cosine map
- **Reversible LSB changes**: Recovery bits allow restoring the encrypted
  image's original LSBs when supplied to extraction
- **Deterministic positions**: Reproduced from the password-derived steganography key

### Implementation API

```cpp
#include "steganography.hpp"

// Embed a bit sequence; returns recovery bits for the changed LSBs
std::vector<bool> recovery = embed_message_caos(image, message_bits, key_bits);

// Extract hidden bits and restore the original LSBs
std::vector<bool> message = extract_message_caos(image, recovery, key_bits);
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
./cuda/bin/cipher.out input.jpg ct1.tif password 3 1 8 10 0 0
./cuda/bin/cipher.out input.jpg ct2.tif password_alt 3 1 8 10 0 0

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
