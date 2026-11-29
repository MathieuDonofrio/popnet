#include "reduce.h"

#include "memory.h"
#include "simd/simd_algorithms.h"
#include "simd/simd_ops_f32.h"
#include "simd/simd_traits.h"
#include "tensor.h"

static constexpr auto mean_finalize = [](auto value, size_t n) {
  const auto divisor = static_cast<f32_t>(n);

  if constexpr (std::same_as<decltype(value), f32_t>)
  {
    return value / divisor;
  }
  else
  {
    return simd::div_f32(value, simd_traits<popnet_dtype_f32>::broadcast(divisor));
  }
};

template <auto init_state_op, auto merge_op, auto horizontal_op, auto finalize_op, popnet_dtype dtype>
POPNET_NO_INLINE void reduce_kernel_contiguous(const void* POPNET_RESTRICT a, void* POPNET_RESTRICT b,
                                               size_t outer_size, size_t reduce_size) noexcept
{
  using traits = simd_traits<dtype>;
  using scalar_t = typename traits::scalar_t;

  const auto* src = static_cast<const scalar_t*>(a);
  auto* dst = static_cast<scalar_t*>(b);

  for (size_t outer = 0; outer < outer_size; ++outer)
  {
    dst[outer] =
        simd_reduce<init_state_op, merge_op, horizontal_op, dtype, finalize_op>(reduce_size, src + outer * reduce_size);
  }
}

template <auto init_state_op, auto merge_op, auto finalize_op, popnet_dtype dtype>
POPNET_NO_INLINE void reduce_kernel_rows(const void* POPNET_RESTRICT a, void* POPNET_RESTRICT b, size_t outer_size,
                                         size_t reduce_size, size_t inner_size) noexcept
{
  using traits = simd_traits<dtype>;
  using scalar_t = typename traits::scalar_t;
  const auto* src = static_cast<const scalar_t*>(a);
  auto* dst = static_cast<scalar_t*>(b);

  for (size_t outer = 0; outer < outer_size; ++outer)
    simd_reduce_rows<init_state_op, merge_op, dtype, finalize_op>(dst + outer * inner_size, reduce_size, inner_size,
                                                                  src + outer * reduce_size * inner_size);
}

struct reduction_group
{
  size_t outer_size;
  size_t reduce_size;
  size_t inner_size;
};

POPNET_INLINE static size_t inner_numel(popnet_shape shape, size_t split_axis)
{
  size_t numel = 1;
  for (size_t i = split_axis; i < POPNET_MAX_DIMS; ++i)
  {
    numel *= shape.dim[i];
  }
  return numel;
}

POPNET_INLINE static reduction_group find_reduction_group(const popnet_shape src, const popnet_shape dst)
{
  POPNET_EXPECT(popnet_valid_shape(src) && popnet_valid_shape(dst));

  for (size_t i = 0; i < POPNET_MAX_DIMS; ++i)
  {
    POPNET_EXPECT(dst.dim[i] == src.dim[i] || dst.dim[i] == 1);
  }

  size_t begin = 0;
  while (begin < POPNET_MAX_DIMS && src.dim[begin] == dst.dim[begin])
  {
    ++begin;
  }

  POPNET_EXPECT(begin < POPNET_MAX_DIMS);

  size_t end = POPNET_MAX_DIMS;
  while (src.dim[end - 1] == dst.dim[end - 1])
  {
    --end;
  }

  reduction_group group{1, 1, inner_numel(src, end)};
  for (size_t i = 0; i < begin; ++i)
  {
    group.outer_size *= src.dim[i];
  }

  for (size_t i = begin; i < end; ++i)
  {
    if (dst.dim[i] != 1)
    {
      POPNET_UNSUPPORTED("Separated reduction groups must be composed as separate operations");
    }
    group.reduce_size *= src.dim[i];
  }

  return group;
}

template <auto init_state_op, auto merge_op, auto horizontal_op, auto finalize_op, popnet_dtype dtype>
POPNET_INLINE static void execute_reduction(const void* src, void* dst, const reduction_group& group)
{
  if (group.inner_size == 1)
  {
    reduce_kernel_contiguous<init_state_op, merge_op, horizontal_op, finalize_op, dtype>(src, dst, group.outer_size,
                                                                                         group.reduce_size);
  }
  else
  {
    reduce_kernel_rows<init_state_op, merge_op, finalize_op, dtype>(src, dst, group.outer_size, group.reduce_size,
                                                                    group.inner_size);
  }
}

template <popnet_op op> POPNET_INLINE static void popnet_compute_reduce(popnet_tensor* dst)
{
  const popnet_tensor* src = dst->src[0];

  if (src->dtype == popnet_dtype_f32 && dst->dtype == popnet_dtype_f32)
  {
    if (src->shape == dst->shape)
    {
      const size_t n = popnet_numel(src->shape);

      // Singleton-axis reductions preserve values bit-for-bit, including signed zero and NaNs.
      popnet_memcpy(dst->data, src->data, n * sizeof(float), memcpy_kind::device_to_device);
      return;
    }
    const auto group = find_reduction_group(src->shape, dst->shape);

    if constexpr (op == popnet_op_reduce_sum)
      execute_reduction<simd::set_zero_f32, simd::add_f32, simd::reduce_sum_f32, identity_finalize, popnet_dtype_f32>(
          src->data, dst->data, group);
    else if constexpr (op == popnet_op_reduce_mean)
      execute_reduction<simd::set_zero_f32, simd::add_f32, simd::reduce_sum_f32, mean_finalize, popnet_dtype_f32>(
          src->data, dst->data, group);
    else if constexpr (op == popnet_op_reduce_product)
      execute_reduction<simd::set_one_f32, simd::mul_f32, simd::reduce_product_f32, identity_finalize,
                        popnet_dtype_f32>(src->data, dst->data, group);
    else if constexpr (op == popnet_op_reduce_min)
      execute_reduction<simd::set_pos_inf_f32, simd::min_f32, simd::reduce_min_f32, identity_finalize,
                        popnet_dtype_f32>(src->data, dst->data, group);
    else if constexpr (op == popnet_op_reduce_max)
      execute_reduction<simd::set_neg_inf_f32, simd::max_f32, simd::reduce_max_f32, identity_finalize,
                        popnet_dtype_f32>(src->data, dst->data, group);
    else
      POPNET_UNSUPPORTED_STATIC("Unsupported reduction operation");
  }
  else
  {
    POPNET_UNSUPPORTED("Reduction requires f32 input and output");
  }
}

void popnet_compute_reduce_sum(popnet_tensor* dst) { popnet_compute_reduce<popnet_op_reduce_sum>(dst); };
void popnet_compute_reduce_mean(popnet_tensor* dst) { popnet_compute_reduce<popnet_op_reduce_mean>(dst); };
void popnet_compute_reduce_product(popnet_tensor* dst) { popnet_compute_reduce<popnet_op_reduce_product>(dst); };
void popnet_compute_reduce_min(popnet_tensor* dst) { popnet_compute_reduce<popnet_op_reduce_min>(dst); };
void popnet_compute_reduce_max(popnet_tensor* dst) { popnet_compute_reduce<popnet_op_reduce_max>(dst); };
