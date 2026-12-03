// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <atomic>
#include <mutex>
#include <thread>

#ifdef _WINDOWS
#include "windows_slim_lock.h"
#endif

namespace diskann {

  class byte_spin_lock {
   public:
    byte_spin_lock() noexcept : _flag(0) {
    }

    byte_spin_lock(const byte_spin_lock &) = delete;
    byte_spin_lock &operator=(const byte_spin_lock &) = delete;

    inline void lock() noexcept {
      unsigned spins = 0;
      while (_flag.exchange(1, std::memory_order_acquire) != 0) {
        do {
          if (++spins < 1024) {
            pause();
          } else {
            spins = 0;
            std::this_thread::yield();
          }
        } while (_flag.load(std::memory_order_relaxed) != 0);
      }
    }

    inline bool try_lock() noexcept {
      return _flag.exchange(1, std::memory_order_acquire) == 0;
    }

    inline void unlock() noexcept {
      _flag.store(0, std::memory_order_release);
    }

   private:
    static inline void pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
      __asm__ __volatile__("yield");
#else
#endif
    }

    std::atomic<unsigned char> _flag;
  };

  static_assert(sizeof(byte_spin_lock) == 1,
                "byte_spin_lock must stay one byte; the per-node lock array is "
                "sized by it at billion scale");

#ifdef _WINDOWS
  using non_recursive_mutex = windows_exclusive_slim_lock;
  using LockGuard = windows_exclusive_slim_lock_guard;
#else
  using non_recursive_mutex = byte_spin_lock;
  using LockGuard = std::lock_guard<non_recursive_mutex>;
#endif
}
