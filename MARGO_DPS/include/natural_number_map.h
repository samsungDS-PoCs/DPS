// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <memory>
#include <type_traits>

#include "boost_dynamic_bitset_fwd.h"

namespace diskann {
  template<typename Key, typename Value>
  class natural_number_map {
   public:
    static_assert(std::is_trivial<Key>::value, "Key must be a trivial type");
    static_assert(std::is_trivial<Value>::value,
                  "Value must be a trivial type");

    struct position {
      size_t _key;
      size_t _keys_already_enumerated;

      bool is_valid() const;
    };

    natural_number_map();

    void   reserve(size_t count);
    size_t size() const;

    void set(Key key, Value value);
    void erase(Key key);

    bool contains(Key key) const;
    bool try_get(Key key, Value& value) const;

    Value get(const position& pos) const;

    position find_first() const;

    position find_next(const position& after_position) const;

    void clear();

   private:
    size_t _size;

    std::vector<Value> _values_vector;

    std::unique_ptr<boost::dynamic_bitset<>> _values_bitset;
  };
}
