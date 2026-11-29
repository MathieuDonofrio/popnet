#include "memory.h"

#include <new>
#include <stdlib.h>
#include <string.h>

#include "ternary.h"

namespace
{
// Separate allocations on cache-line-sized boundaries; use a fallback when the library exposes no hint.
#ifndef __cpp_lib_hardware_interference_size
constexpr size_t alignment = 64;
#else
constexpr size_t alignment = std::hardware_destructive_interference_size;
#endif
} // namespace

size_t popnet_storage_size(popnet_dtype dtype, popnet_shape shape) noexcept
{
  const size_t nelems = popnet_numel(shape);

  size_t size = 0;
  switch (dtype)
  {
  case popnet_dtype_f32:
  {
    if (nelems > SIZE_MAX / sizeof(float)) return 0;
    size = sizeof(float) * nelems;
    break;
  }
  case popnet_dtype_i8: size = nelems; break;
  case popnet_dtype_ternary: size = ternary::storage_bytes(shape); break;
  default: POPNET_UNSUPPORTED("Unsupported CPU allocation dtype"); break;
  }

  // Round the requested buffer size to the allocation alignment on every platform.
  const size_t remainder = size % alignment;
  const size_t padding = remainder ? alignment - remainder : 0;

  if (size > SIZE_MAX - padding) return 0;

  return size + padding;
}

void* popnet_alloc(size_t size) noexcept
{
#ifdef _MSC_VER
  return _aligned_malloc(size, alignment);
#else
  return aligned_alloc(alignment, size);
#endif
}

void popnet_free(void* ptr) noexcept
{
  if (!ptr) return;

#if defined(_MSC_VER)
  _aligned_free(ptr);
#else
  free(ptr);
#endif
}

void popnet_memcpy(void* POPNET_RESTRICT dst, const void* POPNET_RESTRICT src, size_t count,
                   [[maybe_unused]] memcpy_kind kind) noexcept
{
  memcpy(dst, src, count);
}
