// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.


#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <benchmark/benchmark.h>
#include "bgemm.h"
#include "packw-benchmark.h"
#include "utils.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/packw.h"
#include "test/replicable_random_device.h"

static void qb4_packw_wrapper(benchmark::State& state,
                              xnn_qb4_packw_gemm_goi_ukernel_fn ukernel,
                              uint64_t arch_flags, size_t nr, size_t kr,
                              size_t sr, size_t bl) {
  qb4_packw(state, ukernel, nr, kr, sr, bl, /*null_bias=*/false, arch_flags);
}

#define XNN_QB4_UKERNEL(arch_flags, ukernel, nr, kr, sr, bl, kblock, nr_scale, \
                        izp)                                                   \
  BENCHMARK_CAPTURE_BGEMM(qb4_packw_wrapper, ukernel##_, ukernel, arch_flags,  \
                          nr, kr, sr, bl);

#include "src/qb4-packw/qb4-packw.inc"

#undef XNN_QB4_UKERNEL

#if XNN_ARCH_ARM64
static void qd8_qb4w_pack(benchmark::State& state,
                          xnn_pack_weights_and_biases_fn pack) {
  const size_t block_size = state.range(2);
  const size_t k = state.range(0);
  const size_t n = state.range(1);
  xnn_gemm_config config = {};
  config.nr = 16;
  config.log2_kr = 3;
  config.planes = 2;
  const size_t stride = xnn_packed_stride_qb4_weights_and_biases(
      &config, k, block_size, k / 2, sizeof(float));
  xnnpack::Buffer<uint8_t> weights(n * k / 2);
  xnnpack::Buffer<xnn_bfloat16> scales(n * k / block_size);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed(
      round_up(n, config.nr) * stride);
  xnnpack::ReplicableRandomDevice rng;
  xnnpack::fill_uniform_random_bits(weights.data(), weights.size(), rng);
  std::generate(scales.begin(), scales.end(), [&]() {
    return xnn_bfloat16_from_float(0.001f + 0.1f * rng.NextFloat());
  });
  const xnn_qs8_qc4w_packing_params params = {1, 8};
  for (auto _ : state) {
    pack(/*flags=*/0, &config, k, n, /*groups=*/1, block_size, k,
         /*bias=*/nullptr, weights.data(), nullptr, nullptr, 0, nullptr,
         scales.data(), sizeof(float), packed.data(), &params);
  }
  state.SetItemsProcessed(state.iterations() * n * k);
}

BENCHMARK_CAPTURE(qd8_qb4w_pack, reference, xnn_pack_qb4_weights_and_biases)
    ->Args({576, 1536, 32})
    ->Args({1600, 1000, 32})
    ->Args({2048, 8192, 32})
    ->Args({1024, 1024, 64})
    ->Args({1024, 3072, 128})
    ->Args({2048, 8192, 128});
BENCHMARK_CAPTURE(qd8_qb4w_pack, neon_x16c8,
                  xnn_pack_qb4_weights_and_biases__neon_x16c8)
    ->Args({576, 1536, 32})
    ->Args({1600, 1000, 32})
    ->Args({2048, 8192, 32})
    ->Args({1024, 1024, 64})
    ->Args({1024, 3072, 128})
    ->Args({2048, 8192, 128});
#endif  // XNN_ARCH_ARM64

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
