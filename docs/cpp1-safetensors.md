# C++ port, stage 1: loading the weights

The port lives in [`cpp/`](../cpp) and is C++17 with no third-party libraries. The Python
engine stays as the reference each stage is tested against. The file format itself is
explained in the [phase 1 notes](phase1-safetensors.md); this page covers what changes in C++.

| file | job |
|---|---|
| [`json.cpp`](../cpp/src/json.cpp) | JSON parser, for the safetensors header and `config.json` |
| [`safetensors.cpp`](../cpp/src/safetensors.cpp) | maps the file, validates the header, widens bf16 |
| [`config.cpp`](../cpp/src/config.cpp) | hyperparameters and the shapes they imply |
| [`inspect.cpp`](../cpp/tools/inspect.cpp) | command-line tool: list tensors, or dump one |

## What C++ makes us handle

- **Mapping the file.** `mmap` makes the file's bytes appear at an address, and the OS reads
  pages in when they are touched. Listing the 988 MB model reads only its header. The mapping
  must be released, so `SafeTensorsFile` unmaps in its destructor and can't be copied.
- **Untrusted sizes.** Python integers never overflow; a 64-bit `size_t` does. A shape of
  [2³², 2³²] multiplies to exactly 0, which would "match" an empty byte range and then be
  read as a gigantic tensor. The shape product is checked for overflow.
- **Pointers have no bounds.** NumPy refuses a view past the end of a buffer; a pointer
  doesn't. The check that tensors tile the buffer exactly is what makes `raw()` safe.
- **Reinterpreting bits.** Casting a `uint32_t*` to a `float*` is undefined behaviour, so
  bf16 widening uses `memcpy`, which compiles down to a plain move.
- **Alignment.** The header can have any length, so a tensor may start at an odd address.
  `memcpy` handles that too.
- **Recursion.** The JSON parser calls itself once per nesting level, so depth is capped at
  128. Otherwise a file of a million `[` would overflow the stack.

## Verification

[`tests/test_cpp_safetensors.py`](../tests/test_cpp_safetensors.py):

- All 290 tensors match the official `safetensors` library byte for byte, both as stored and
  widened to float32, and their shapes match `config.json`.
- All 65,536 bf16 bit patterns widen exactly, NaNs included, from an odd address.
- 18 malformed files are each rejected with the right message, and 300 randomly damaged
  files never cause a crash or a sanitizer report.
- Four planted bugs (wrong bf16 shift, no overflow check, no gap check, wrong surrogate
  arithmetic) are each caught.

The malformed files run under AddressSanitizer and UndefinedBehaviorSanitizer. On macOS 26,
Apple clang 17's AddressSanitizer hangs before `main()` even in an empty program, so the test
uses Homebrew's LLVM if it is installed and falls back to UndefinedBehaviorSanitizer alone.
