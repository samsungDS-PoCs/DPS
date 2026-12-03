// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <memory>
#include <type_traits>

#include "boost_dynamic_bitset_fwd.h"

namespace diskann {
  template<typename T>
  class natural_number_set {
   public:
    static_assert(std::is_trivial<T>::value,
                  "Identifier must be a trivial type");

    natural_number_set();

    bool   is_empty() const;
    void   reserve(size_t count);
    void   insert(T id);
    T      pop_any();
    void   clear();
    size_t size() const;
    bool   is_in_set(T id) const;

   private:
    std::vector<T> _values_vector;

    std::unique_ptr<boost::dynamic_bitset<>> _values_bitset;
  };
}
