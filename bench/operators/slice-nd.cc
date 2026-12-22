// Copyright 2026 The XNNPACK Authors
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <benchmark/benchmark.h>
#include <pthreadpool.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>

#include "bench/utils.h"
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"

static void xnnpack_slice_nd_x32(benchmark::State& state) {
  const size_t rows = state.range(0);
  const size_t stride = state.range(1);
  const size_t width = state.range(2);
  const size_t input_shape[] = {rows, stride};
  const size_t offsets[] = {0, stride - width};
  const size_t sizes[] = {rows, width};
  xnnpack::Buffer<uint32_t> input(rows * stride, xnnpack::XnnExtraBytes);
  xnnpack::Buffer<uint32_t> output(rows * width);
  std::iota(input.begin(), input.end(), 0);

  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> threadpool(
      pthreadpool_create(FLAGS_num_threads), pthreadpool_destroy);
  if (pthreadpool_get_threads_count(threadpool.get()) !=
      static_cast<size_t>(FLAGS_num_threads)) {
    state.SkipWithError("requested thread count is unavailable");
    return;
  }
  xnn_operator_t op = nullptr;
  if (xnn_initialize(nullptr) != xnn_status_success ||
      xnn_create_slice_nd_x32(0, &op) != xnn_status_success) {
    state.SkipWithError("failed to create slice operator");
    return;
  }
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> slice_op(
      op, xnn_delete_operator);
  if (xnn_reshape_slice_nd_x32(slice_op.get(), 2, input_shape, offsets, sizes,
                               threadpool.get()) != xnn_status_success ||
      xnn_setup_slice_nd_x32(slice_op.get(), input.data(), output.data()) !=
          xnn_status_success) {
    state.SkipWithError("failed to set up slice operator");
    return;
  }
  for (auto _ : state) {
    if (xnn_run_operator(slice_op.get(), threadpool.get()) !=
        xnn_status_success) {
      state.SkipWithError("failed to run slice operator");
      break;
    }
  }
  const size_t bytes_per_iteration = 2 * rows * width * sizeof(uint32_t);
  state.SetBytesProcessed(state.iterations() * bytes_per_iteration);
}

BENCHMARK(xnnpack_slice_nd_x32)
    ->ArgNames({"rows", "stride", "width"})
    ->Args({127, 17, 1})
    ->Args({128, 17, 1})
    ->Args({257, 36, 32})
    ->Args({1568, 17, 1})
    ->Args({1568, 17, 16})
    ->Args({3136, 48, 16})
    ->Args({3136, 48, 33})
    ->UseRealTime();

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
