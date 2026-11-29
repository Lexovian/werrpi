/*
 * WERR-Pi Native C11 / OpenMP Constant-Storage (O(1) RAM) Pi Digit Extraction Kernel (v2)
 * Implements 106-bit IEEE-754 Double-Double (hi, lo) Bellard (1997) and BBP (1995)
 * with Left-to-Right Binary Montgomery Modular Exponentiation.
 */
#ifndef WERRPI_BELLARD_H
#define WERRPI_BELLARD_H

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #define WERRPI_API __declspec(dllexport)
#else
  #define WERRPI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 106-bit Double-Double chunk evaluators (outputs exact (hi, lo) mod 1.0) */
WERRPI_API void werrpi_bellard_chunk_dd(
    uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads,
    double *out_hi, double *out_lo
);
WERRPI_API void werrpi_bbp_chunk_dd(
    uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads,
    double *out_hi, double *out_lo
);

/* Legacy 53-bit wrappers (backed by 106-bit kernel) */
WERRPI_API double werrpi_bellard_chunk(uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads);
WERRPI_API double werrpi_bbp_chunk(uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads);
WERRPI_API double werrpi_bellard_full(uint64_t hex_pos, int num_threads);
WERRPI_API double werrpi_bbp_full(uint64_t hex_pos, int num_threads);

/* Extracts up to 24 uppercase hex digits using full 106-bit Double-Double precision */
WERRPI_API int werrpi_pi_hex_digits(uint64_t hex_pos, int num_digits, int algo, int num_threads, char *out_buf);

#ifdef __cplusplus
}
#endif

#endif /* WERRPI_BELLARD_H */
