// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include "common_includes.h"
#include "utils.h"

namespace math_utils {

  float calc_distance(float* vec_1, float* vec_2, size_t dim);

  void compute_vecs_l2sq(float* vecs_l2sq, float* data, const size_t num_points,
                         const size_t dim);

  void rotate_data_randomly(float* data, size_t num_points, size_t dim,
                            float* rot_mat, float*& new_mat,
                            bool transpose_rot = false);

  void compute_closest_centers_in_block(
      const float* const data, const size_t num_points, const size_t dim,
      const float* const centers, const size_t num_centers,
      const float* const docs_l2sq, const float* const centers_l2sq,
      uint32_t* center_index, float* const dist_matrix, size_t k = 1);

  void compute_closest_centers(float* data, size_t num_points, size_t dim,
                               float* pivot_data, size_t num_centers, size_t k,
                               uint32_t*            closest_centers_ivf,
                               std::vector<size_t>* inverted_index = NULL,
                               float*               pts_norms_squared = NULL);

  void process_residuals(float* data_load, size_t num_points, size_t dim,
                         float* cur_pivot_data, size_t num_centers,
                         uint32_t* closest_centers, bool to_subtract);

}

namespace kmeans {

  float lloyds_iter(float* data, size_t num_points, size_t dim, float* centers,
                    size_t num_centers, float* docs_l2sq,
                    std::vector<size_t>* closest_docs,
                    uint32_t*&           closest_center);

  float run_lloyds(float* data, size_t num_points, size_t dim, float* centers,
                   const size_t num_centers, const size_t max_reps,
                   std::vector<size_t>* closest_docs, uint32_t* closest_center);

  void selecting_pivots(float* data, size_t num_points, size_t dim,
                        float* pivot_data, size_t num_centers);

  void kmeanspp_selecting_pivots(float* data, size_t num_points, size_t dim,
                                 float* pivot_data, size_t num_centers);
}
