// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "Windows.h"

namespace diskann {
  class windows_exclusive_slim_lock {
   public:
    windows_exclusive_slim_lock() : _lock(SRWLOCK_INIT) {
    }

    windows_exclusive_slim_lock(const windows_exclusive_slim_lock&) = delete;
    windows_exclusive_slim_lock& operator=(const windows_exclusive_slim_lock&) =
        delete;

    void lock() {
      return AcquireSRWLockExclusive(&_lock);
    }

    bool try_lock() {
      return TryAcquireSRWLockExclusive(&_lock) != FALSE;
    }

    void unlock() {
      return ReleaseSRWLockExclusive(&_lock);
    }

   private:
    SRWLOCK _lock;
  };

  class windows_exclusive_slim_lock_guard {
   public:
    windows_exclusive_slim_lock_guard(windows_exclusive_slim_lock& p_lock)
        : _lock(p_lock) {
      _lock.lock();
    }

    windows_exclusive_slim_lock_guard(
        const windows_exclusive_slim_lock_guard&) = delete;
    windows_exclusive_slim_lock_guard& operator=(
        const windows_exclusive_slim_lock_guard&) = delete;

    ~windows_exclusive_slim_lock_guard() {
      _lock.unlock();
    }

   private:
    windows_exclusive_slim_lock& _lock;
  };
}
