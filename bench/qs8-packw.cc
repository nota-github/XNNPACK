// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <benchmark/benchmark.h>

#include "bench/bgemm.h"
#include "bench/packw-benchmark.h"
#include "bench/utils.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/packw.h"
#include "test/replicable_random_device.h"

#define XNN_QS8_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale, \
                        izp)                                               \
  BENCHMARK_CAPTURE_BGEMM(qs8_packw, ukernel##_, ukernel, nr, kr, sr,      \
                          arch_flags);

#define XNN_QS8_GIO_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale, \
                            izp)                                               \
  BENCHMARK_CAPTURE_BGEMM(qs8_gio_packw, ukernel##_, ukernel, nr, kr, sr,      \
                          arch_flags);

#include "src/qs8-packw/qs8-packw.inc"

#undef XNN_QS8_UKERNEL

#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
static void qp8_f32_pack(benchmark::State& state, bool qc4w) {
  const size_t k = state.range(0);
  const size_t n = state.range(1);
  xnn_gemm_config config = {};
  config.nr = state.range(2);
  config.log2_kr = 2;
  config.planes = qc4w ? 2 : 1;
  const auto pack = qc4w ? xnn_pack_kai_qs4_weights_and_biases_sme
                         : xnn_pack_kai_qs8_weights_and_biases;
  const auto stride = qc4w ? xnn_packed_stride_kai_qs4_weights_and_biases_sme
                           : xnn_packed_stride_kai_qs8_weights_and_biases;
  const xnn_qs8_qc4w_packing_params params4 = {1, 8};
  const xnn_qs8_qc8w_packing_params params8 = {1, 1.0f};
  const void* params = qc4w ? static_cast<const void*>(&params4) : &params8;
  xnnpack::Buffer<uint8_t> weights(n * k / config.planes);
  xnnpack::Buffer<float> scales(n, 0.125f);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed(
      round_up(n, config.nr) * stride(&config, k, 0, k, sizeof(float)));
  xnnpack::ReplicableRandomDevice rng;
  xnnpack::fill_uniform_random_bits(weights.data(), weights.size(), rng);
  for (auto _ : state) {
    pack(/*flags=*/0, &config, k, n, /*groups=*/1, 0, k, nullptr,
         weights.data(), nullptr, nullptr, 0, nullptr, scales.data(),
         sizeof(float), packed.data(), params);
  }
  state.SetItemsProcessed(state.iterations() * n * k);
}

BENCHMARK_CAPTURE(qp8_f32_pack, qc4w, true)
    ->Args({32, 64, 64})
    ->Args({3072, 3072, 64})
    ->Args({3072, 9216, 64})
    ->Args({3072, 16384, 64})
    ->Args({8192, 3072, 64});
BENCHMARK_CAPTURE(qp8_f32_pack, qc8w, false)
    ->Args({32, 64, 64})
    ->Args({512, 1024, 4})
    ->Args({3072, 32064, 64});
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
