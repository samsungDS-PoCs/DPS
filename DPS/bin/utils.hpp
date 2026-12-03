#pragma once

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cassert>
#include <fstream>
#include <set>

#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

inline double elapsed() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

inline float *fvecs_read(const char *fname, size_t *d_out, size_t *n_out) {
  FILE *f = fopen(fname, "r");
  if (!f) {
    fprintf(stderr, "could not open %s\n", fname);
    perror("");
    abort();
  }
  int d;
  fread(&d, 1, sizeof(int), f);
  assert((d > 0 && d < 1000000) || !"unreasonable dimension");
  fseek(f, 0, SEEK_SET);
  struct stat st;
  fstat(fileno(f), &st);
  size_t sz = st.st_size;
  assert(sz % ((d + 1) * 4) == 0 || !"weird file size");
  size_t n = sz / ((d + 1) * 4);

  *d_out = d;
  *n_out = n;
  float *x = new float[n * (d + 1)];
  size_t nr = fread(x, sizeof(float), n * (d + 1), f);
  assert(nr == n * (d + 1) || !"could not read whole file");

  for (size_t i = 0; i < n; i++)
    memmove(x + i * d, x + 1 + i * (d + 1), d * sizeof(*x));

  fclose(f);
  return x;
}

inline int *ivecs_read(const char *fname, size_t *d_out, size_t *n_out) {
  return (int *)fvecs_read(fname, d_out, n_out);
}

template <class T>
inline T* bin_read(const char* fname, size_t &d_out, size_t &n_out) {
  std::ifstream ifile(fname, std::ios::binary);
  int npts, ndims;
  ifile.read((char *)&npts, sizeof(int32_t));
  ifile.read((char *)&ndims, sizeof(int32_t));
  d_out = ndims;
  n_out = npts;
  T* result = new T[1l * ndims * npts];
  ifile.read((char *) result, sizeof(T) * ndims * npts);
  return result;
}

inline float calc_recall(int* res, int* gt, int num, int dim, int k) {
  int cnt = 0;
  assert(k <= dim);
  for (int i = 0; i < num; i++) {
    std::set<int> s(gt + i * dim, gt + i * dim + k);
    for (int j = 0; j < k; j++) {
      if (s.find(res[i * k + j]) != s.end()) {
        cnt++;
      }
    }
  }
  return 1.0 * cnt / (num * k);
}

inline float calc_recall_distinct(int* res, int* gt, int num, int dim, int k,
                                  double* dup_slots_per_query = nullptr,
                                  double* frac_queries_with_dup = nullptr) {
  int cnt = 0;
  long long dup_slots = 0;
  long long q_with_dup = 0;
  assert(k <= dim);
  for (int i = 0; i < num; i++) {
    std::set<int> s(gt + i * dim, gt + i * dim + k);
    std::set<int> r(res + (size_t)i * k, res + (size_t)i * k + k);
    for (int x : r) {
      if (s.find(x) != s.end()) cnt++;
    }
    int dup = k - (int)r.size();
    dup_slots += dup;
    if (dup > 0) q_with_dup++;
  }
  if (dup_slots_per_query) *dup_slots_per_query = 1.0 * dup_slots / num;
  if (frac_queries_with_dup) *frac_queries_with_dup = 1.0 * q_with_dup / num;
  return 1.0 * cnt / (num * k);
}

template <class T = uint8_t>
inline T *bvecs_read(const char *fname, size_t *d_out, size_t *n_out) {
  static_assert(sizeof(T) == 1, "bvecs framing is one byte per element");
  FILE *f = fopen(fname, "r");
  if (!f) {
    fprintf(stderr, "could not open %s\n", fname);
    perror("");
    abort();
  }
  int d;
  fread(&d, 1, sizeof(int), f);
  assert((d > 0 && d < 1000000) || !"unreasonable dimension");
  fseek(f, 0, SEEK_SET);
  struct stat st;
  fstat(fileno(f), &st);
  size_t sz = st.st_size;
  assert(sz % (d + 4) == 0 || !"weird file size");
  size_t n = sz / (d + 4);

  *d_out = d;
  *n_out = n;
  T *x = new T [n * (d + 4)];
  size_t nr = fread(x, sizeof(T), n * (d + 4), f);
  assert(nr == n * (d + 4) || !"could not read whole file");

  for (size_t i = 0; i < n; i++)
    memmove(x + i * d, x + 4 + i * (d + 4), d * sizeof(*x));

  fclose(f);
  return x;
}
