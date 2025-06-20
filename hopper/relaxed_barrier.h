#pragma once

#include <cute/tensor.hpp>

namespace flash {

using namespace cute;

// Shamelessly copied from `cutlass::GenericBarrier`.
template <class Sync> struct RelaxedBarrier {
  using T = int;

protected:
  CUTLASS_DEVICE
  static int ld_relaxed(int *ptr) {
    int state = 0;
    asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];\n"
                 : "=r"(state)
                 : "l"(ptr));
    return state;
  }

  CUTLASS_DEVICE
  static void red_release(int *ptr, int val) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n"
                 :
                 : "l"(ptr), "r"(val));
  }

  CUTLASS_DEVICE
  static void red_relaxed(int *ptr, int val) {
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n"
                 :
                 : "l"(ptr), "r"(val));
  }

public:
  CUTLASS_DEVICE
  static void wait_eq(void *lock_ptr, int thread_idx, int flag_idx, T val = 1,
                      T token = -1) {
    T *flag_ptr = reinterpret_cast<T *>(lock_ptr) + flag_idx;

    if (thread_idx == 0) {
      auto x = token;
      while (x != val) {
        x = ld_relaxed(flag_ptr);
      }
    }
    Sync::sync();
  }

  CUTLASS_DEVICE
  static T try_wait_eq(void *lock_ptr, int thread_idx, int flag_idx,
                       T val = 1) {
    T *flag_ptr = reinterpret_cast<T *>(lock_ptr) + flag_idx;

    if (thread_idx == 0) {
      return ld_relaxed(flag_ptr);
    } else {
      return val - 1; // Never equals. This is not used later.
    }
  }

  CUTLASS_DEVICE
  static void arrive_inc(void *lock_ptr, int thread_idx, int flag_idx,
                         T val = 1) {
    T *flag_ptr = reinterpret_cast<T *>(lock_ptr) + flag_idx;

    Sync::sync();
    if (thread_idx == 0) {
      red_release(flag_ptr, val);
    }
  }

  CUTLASS_DEVICE
  static void arrive_inc_relaxed(void *lock_ptr, int thread_idx, int flag_idx,
                                 T val = 1) {
    T *flag_ptr = reinterpret_cast<T *>(lock_ptr) + flag_idx;

    if (thread_idx == 0) {
      red_relaxed(flag_ptr, val);
    }
  }
};

} // namespace flash
