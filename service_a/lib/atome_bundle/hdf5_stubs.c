#define H5_USE_200_API 1
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>
#include <hdf5.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t atome_h5_mutex = PTHREAD_MUTEX_INITIALIZER;

static void silence_h5_errors_locked(void) {
  static int silenced = 0;
  if (!silenced) {
    H5Eset_auto2(H5E_DEFAULT, NULL, NULL);
    silenced = 1;
  }
}

static void fail_with_path(const char *op, value v_path) {
  char buf[512];
  const char *p = String_val(v_path);
  snprintf(buf, sizeof(buf), "%s failed for '%s'", op, p ? p : "<null>");
  caml_failwith(buf);
}

/* Creation property list of class [cls] with HDF5 object time tracking disabled, or
   H5P_DEFAULT if it cannot be made. Group, dataset and root-group headers otherwise record
   creation/modification times, so byte-identical inputs built a second apart produced
   different bundle.h5 files and bundle_sha256 digests. */
static hid_t untimed_create_plist(hid_t cls) {
  hid_t pl = H5Pcreate(cls);
  if (pl < 0) return H5P_DEFAULT;
  if (H5Pset_obj_track_times(pl, 0) < 0) {
    H5Pclose(pl);
    return H5P_DEFAULT;
  }
  return pl;
}

static void close_plist(hid_t pl) {
  if (pl != H5P_DEFAULT) H5Pclose(pl);
}

static int ensure_parent_groups(hid_t fid, const char *dset_path) {
  if (!dset_path || dset_path[0] != '/') return -1;
  const char *last_slash = strrchr(dset_path, '/');
  if (!last_slash || last_slash == dset_path) return 0;

  size_t dir_len = (size_t)(last_slash - dset_path);
  char *buf = (char *)malloc(dir_len + 1);
  if (!buf) return -1;

  size_t pos = 0;
  const char *p = dset_path + 1;
  while (p < last_slash) {
    const char *slash = memchr(p, '/', (size_t)(last_slash - p));
    size_t seg_len = slash ? (size_t)(slash - p) : (size_t)(last_slash - p);
    if (seg_len == 0) {
      p++;
      continue;
    }
    buf[pos++] = '/';
    memcpy(buf + pos, p, seg_len);
    pos += seg_len;
    buf[pos] = '\0';

    htri_t ex = H5Lexists(fid, buf, H5P_DEFAULT);
    if (ex < 0) {
      free(buf);
      return -1;
    }
    if (ex == 0) {
      hid_t gcpl = untimed_create_plist(H5P_GROUP_CREATE);
      hid_t g = H5Gcreate2(fid, buf, H5P_DEFAULT, gcpl, H5P_DEFAULT);
      close_plist(gcpl);
      if (g < 0) {
        free(buf);
        return -1;
      }
      H5Gclose(g);
    }
    p += seg_len;
    if (slash) p++;
  }
  free(buf);
  return 0;
}

static int extract_dims(value v_dims, int *out_ndims, hsize_t hdims[16], size_t *out_expected) {
  mlsize_t ndims_u = Wosize_val(v_dims);
  if (ndims_u > 16) return -1;
  int ndims = (int)ndims_u;
  size_t expected = 1;
  for (int i = 0; i < ndims; i++) {
    intnat d = Long_val(Field(v_dims, i));
    if (d < 0) return -1;
    hdims[i] = (hsize_t)d;
    if ((size_t)d == 0) {
      expected = 0;
    } else if (expected > 0 && (size_t)d > SIZE_MAX / expected) {
      return -1;
    } else {
      expected *= (size_t)d;
    }
  }
  *out_ndims = ndims;
  *out_expected = expected;
  return 0;
}

static int write_dataset_c(
    hid_t fid,
    const char *path,
    hid_t file_type,
    hid_t mem_type,
    int ndims,
    const hsize_t hdims[16],
    size_t expected,
    const void *data,
    size_t data_len
) {
  if (expected != data_len) return -1;
  if (ensure_parent_groups(fid, path) < 0) return -1;

  hid_t space = (ndims == 0) ? H5Screate(H5S_SCALAR) : H5Screate_simple(ndims, hdims, NULL);
  if (space < 0) return -1;
  hid_t dcpl = untimed_create_plist(H5P_DATASET_CREATE);
  hid_t dset = H5Dcreate2(fid, path, file_type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
  close_plist(dcpl);
  if (dset < 0) {
    H5Sclose(space);
    return -1;
  }
  herr_t st = 0;
  if (expected > 0) {
    st = H5Dwrite(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
  }
  H5Dclose(dset);
  H5Sclose(space);
  return (st < 0) ? -1 : 0;
}

static int write_dataset_unlocked(
    hid_t fid,
    const char *path_dup,
    hid_t file_type,
    hid_t mem_type,
    int ndims,
    const hsize_t hdims[16],
    size_t expected,
    const void *data,
    size_t data_len
) {
  caml_release_runtime_system();
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  int rc = write_dataset_c(
      fid, path_dup, file_type, mem_type, ndims, hdims, expected, data, data_len);
  pthread_mutex_unlock(&atome_h5_mutex);
  caml_acquire_runtime_system();
  return rc;
}

static int path_exists_rec(hid_t fid, const char *path) {
  if (fid < 0 || !path || path[0] != '/') return -1;
  const char *p = path + 1;
  if (*p == '\0') return 1;
  size_t len = strlen(path);
  char *buf = (char *)malloc(len + 1);
  if (!buf) return -1;
  size_t pos = 0;
  while (*p != '\0') {
    const char *slash = strchr(p, '/');
    size_t seg_len = slash ? (size_t)(slash - p) : strlen(p);
    if (seg_len == 0) {
      p++;
      continue;
    }
    buf[pos++] = '/';
    memcpy(buf + pos, p, seg_len);
    pos += seg_len;
    buf[pos] = '\0';
    htri_t ex = H5Lexists(fid, buf, H5P_DEFAULT);
    if (ex <= 0) {
      free(buf);
      return (ex < 0) ? -1 : 0;
    }
    p += seg_len;
    if (slash) p++;
  }
  free(buf);
  return 1;
}

CAMLprim value caml_atome_h5_libversion(value v_unit) {
  CAMLparam1(v_unit);
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  unsigned maj = 0, min = 0, rel = 0;
  herr_t rc = H5get_libversion(&maj, &min, &rel);
  pthread_mutex_unlock(&atome_h5_mutex);
  if (rc < 0) {
    caml_failwith("H5get_libversion failed");
  }
  char buf[64];
  snprintf(buf, sizeof(buf), "%u.%u.%u", maj, min, rel);
  CAMLreturn(caml_copy_string(buf));
}

CAMLprim value caml_atome_h5_open_readonly(value v_path) {
  CAMLparam1(v_path);
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  hid_t fid = H5Fopen(String_val(v_path), H5F_ACC_RDONLY, H5P_DEFAULT);
  pthread_mutex_unlock(&atome_h5_mutex);
  if (fid < 0) fail_with_path("H5Fopen", v_path);
  CAMLreturn(caml_copy_int64((int64_t)fid));
}

CAMLprim value caml_atome_h5_exists(value v_fid, value v_path) {
  CAMLparam2(v_fid, v_path);
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  int rc = path_exists_rec((hid_t)Int64_val(v_fid), String_val(v_path));
  pthread_mutex_unlock(&atome_h5_mutex);
  if (rc < 0) fail_with_path("H5Lexists", v_path);
  CAMLreturn(Val_bool(rc > 0));
}

CAMLprim value caml_atome_h5_read_f64_shaped(value v_fid, value v_path) {
  CAMLparam2(v_fid, v_path);
  CAMLlocal3(v_dims, v_ba, v_pair);
  int ndims = 0;
  hsize_t hdims[16];
  hssize_t npts = 0;
  double *tmp = NULL;
  const char *err_op = NULL;
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) fail_with_path("strdup (f64 read)", v_path);
  hid_t fid = (hid_t)Int64_val(v_fid);

  caml_release_runtime_system();
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  hid_t dset = H5Dopen2(fid, path_dup, H5P_DEFAULT);
  if (dset < 0) {
    err_op = "H5Dopen2 (f64)";
  } else {
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
      err_op = "H5Dget_space (f64)";
    } else {
      ndims = H5Sget_simple_extent_ndims(space);
      if (ndims < 0 || ndims > 16) {
        err_op = "H5Sget_simple_extent_ndims (f64)";
      } else if (ndims > 0 && H5Sget_simple_extent_dims(space, hdims, NULL) < 0) {
        err_op = "H5Sget_simple_extent_dims (f64)";
      } else {
        npts = H5Sget_simple_extent_npoints(space);
        if (npts < 0 || (size_t)npts > SIZE_MAX / sizeof(double)) {
          err_op = "H5Sget_simple_extent_npoints (f64)";
        } else if (npts > 0) {
          tmp = (double *)malloc((size_t)npts * sizeof(double));
          if (!tmp) {
            err_op = "malloc (f64)";
          } else if (H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, tmp) < 0) {
            free(tmp);
            tmp = NULL;
            err_op = "H5Dread (f64)";
          }
        }
      }
      H5Sclose(space);
    }
    H5Dclose(dset);
  }
  pthread_mutex_unlock(&atome_h5_mutex);
  caml_acquire_runtime_system();
  free(path_dup);
  if (err_op) fail_with_path(err_op, v_path);

  v_dims = (ndims == 0) ? Atom(0) : caml_alloc_tuple(ndims);
  for (int i = 0; i < ndims; i++) {
    Store_field(v_dims, i, Val_long((intnat)hdims[i]));
  }
  intnat ba_dims[1] = { (intnat)npts };
  v_ba = caml_ba_alloc(CAML_BA_FLOAT64 | CAML_BA_C_LAYOUT, 1, NULL, ba_dims);
  if (npts > 0 && tmp) {
    memcpy(Caml_ba_array_val(v_ba)->data, tmp, (size_t)npts * sizeof(double));
  }
  free(tmp);
  v_pair = caml_alloc_tuple(2);
  Store_field(v_pair, 0, v_dims);
  Store_field(v_pair, 1, v_ba);
  CAMLreturn(v_pair);
}

CAMLprim value caml_atome_h5_read_f64_flat(value v_fid, value v_path) {
  CAMLparam2(v_fid, v_path);
  CAMLlocal1(v_pair);
  v_pair = caml_atome_h5_read_f64_shaped(v_fid, v_path);
  CAMLreturn(Field(v_pair, 1));
}

CAMLprim value caml_atome_h5_read_i64_flat(value v_fid, value v_path) {
  CAMLparam2(v_fid, v_path);
  CAMLlocal1(v_ba);
  hssize_t npts = 0;
  int64_t *tmp = NULL;
  const char *err_op = NULL;
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) fail_with_path("strdup (i64 read)", v_path);
  hid_t fid = (hid_t)Int64_val(v_fid);

  caml_release_runtime_system();
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  hid_t dset = H5Dopen2(fid, path_dup, H5P_DEFAULT);
  if (dset < 0) {
    err_op = "H5Dopen2 (i64)";
  } else {
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
      err_op = "H5Dget_space (i64)";
    } else {
      npts = H5Sget_simple_extent_npoints(space);
      if (npts < 0 || (size_t)npts > SIZE_MAX / sizeof(int64_t)) {
        err_op = "H5Sget_simple_extent_npoints (i64)";
      } else if (npts > 0) {
        tmp = (int64_t *)malloc((size_t)npts * sizeof(int64_t));
        if (!tmp) {
          err_op = "malloc (i64)";
        } else if (H5Dread(dset, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, tmp) < 0) {
          free(tmp);
          tmp = NULL;
          err_op = "H5Dread (i64)";
        }
      }
      H5Sclose(space);
    }
    H5Dclose(dset);
  }
  pthread_mutex_unlock(&atome_h5_mutex);
  caml_acquire_runtime_system();
  free(path_dup);
  if (err_op) fail_with_path(err_op, v_path);

  intnat ba_dims[1] = { (intnat)npts };
  v_ba = caml_ba_alloc(CAML_BA_INT64 | CAML_BA_C_LAYOUT, 1, NULL, ba_dims);
  if (npts > 0 && tmp) {
    memcpy(Caml_ba_array_val(v_ba)->data, tmp, (size_t)npts * sizeof(int64_t));
  }
  free(tmp);
  CAMLreturn(v_ba);
}

CAMLprim value caml_atome_h5_read_strings(value v_fid, value v_path) {
  CAMLparam2(v_fid, v_path);
  CAMLlocal2(v_arr, v_str);
  hssize_t npts = 0;
  char **copies = NULL;
  size_t *lens = NULL;
  const char *err_op = NULL;

  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  hid_t fid = (hid_t)Int64_val(v_fid);
  hid_t dset = H5Dopen2(fid, String_val(v_path), H5P_DEFAULT);
  if (dset < 0) {
    err_op = "H5Dopen2 (str)";
  } else {
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
      err_op = "H5Dget_space (str)";
    } else {
      hid_t ftype = H5Dget_type(dset);
      if (ftype < 0) {
        err_op = "H5Dget_type (str)";
      } else {
        npts = H5Sget_simple_extent_npoints(space);
        if (npts < 0 || (size_t)npts > SIZE_MAX / sizeof(char *)) {
          err_op = "H5Sget_simple_extent_npoints (str)";
        } else if (npts > 0) {
          if (H5Tget_class(ftype) != H5T_STRING) {
            err_op = "H5Tget_class != H5T_STRING";
          } else {
            htri_t is_vlen = H5Tis_variable_str(ftype);
            if (is_vlen < 0) {
              err_op = "H5Tis_variable_str (str)";
            } else {
              copies = (char **)calloc((size_t)npts, sizeof(char *));
              lens = (size_t *)calloc((size_t)npts, sizeof(size_t));
              if (!copies || !lens) {
                err_op = "calloc (str copies)";
              } else if (is_vlen > 0) {
                hid_t mtype = H5Tcopy(H5T_C_S1);
                if (mtype < 0 || H5Tset_size(mtype, H5T_VARIABLE) < 0) {
                  err_op = "H5Tset_size(H5T_VARIABLE)";
                } else {
                  char **rbuf = (char **)calloc((size_t)npts, sizeof(char *));
                  if (!rbuf) {
                    err_op = "calloc (vlen str)";
                  } else if (H5Dread(dset, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, rbuf) < 0) {
                    err_op = "H5Dread (vlen str)";
                  } else {
                    for (hssize_t i = 0; i < npts; i++) {
                      const char *src = rbuf[i] ? rbuf[i] : "";
                      size_t sl = strlen(src);
                      copies[i] = (char *)malloc(sl + 1);
                      if (!copies[i]) {
                        err_op = "malloc (vlen str copy)";
                        break;
                      }
                      memcpy(copies[i], src, sl + 1);
                      lens[i] = sl;
                    }
#if H5_VERSION_GE(1, 12, 0)
                    H5Treclaim(mtype, space, H5P_DEFAULT, rbuf);
#else
                    H5Dvlen_reclaim(mtype, space, H5P_DEFAULT, rbuf);
#endif
                  }
                  free(rbuf);
                }
                if (mtype >= 0) H5Tclose(mtype);
              } else {
                size_t slen = H5Tget_size(ftype);
                if (slen == 0 || (size_t)npts > SIZE_MAX / slen) {
                  err_op = "H5Tget_size == 0";
                } else {
                  char *rbuf = (char *)calloc((size_t)npts, slen);
                  if (!rbuf) {
                    err_op = "calloc (fixed str)";
                  } else if (H5Dread(dset, ftype, H5S_ALL, H5S_ALL, H5P_DEFAULT, rbuf) < 0) {
                    err_op = "H5Dread (fixed str)";
                  } else {
                    for (hssize_t i = 0; i < npts; i++) {
                      const char *item = rbuf + ((size_t)i * slen);
                      size_t actual = strnlen(item, slen);
                      copies[i] = (char *)malloc(actual + 1);
                      if (!copies[i]) {
                        err_op = "malloc (fixed str copy)";
                        break;
                      }
                      memcpy(copies[i], item, actual);
                      copies[i][actual] = '\0';
                      lens[i] = actual;
                    }
                  }
                  free(rbuf);
                }
              }
            }
          }
        }
        H5Tclose(ftype);
      }
      H5Sclose(space);
    }
    H5Dclose(dset);
  }
  pthread_mutex_unlock(&atome_h5_mutex);

  if (err_op) {
    if (copies) {
      for (hssize_t i = 0; i < npts; i++) free(copies[i]);
      free(copies);
    }
    free(lens);
    fail_with_path(err_op, v_path);
  }
  if (npts == 0) {
    CAMLreturn(Atom(0));
  }

  v_arr = caml_alloc((mlsize_t)npts, 0);
  for (hssize_t i = 0; i < npts; i++) {
    Store_field(v_arr, (mlsize_t)i, Val_emptylist);
  }
  for (hssize_t i = 0; i < npts; i++) {
    v_str = caml_alloc_initialized_string(lens[i], copies[i]);
    Store_field(v_arr, (mlsize_t)i, v_str);
    free(copies[i]);
    copies[i] = NULL;
  }
  free(copies);
  free(lens);
  CAMLreturn(v_arr);
}

CAMLprim value caml_atome_h5_create(value v_path) {
  CAMLparam1(v_path);
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  hid_t fcpl = untimed_create_plist(H5P_FILE_CREATE);
  hid_t fid = H5Fcreate(String_val(v_path), H5F_ACC_TRUNC, fcpl, H5P_DEFAULT);
  close_plist(fcpl);
  pthread_mutex_unlock(&atome_h5_mutex);
  if (fid < 0) fail_with_path("H5Fcreate", v_path);
  CAMLreturn(caml_copy_int64((int64_t)fid));
}

CAMLprim value caml_atome_h5_close(value v_fid) {
  CAMLparam1(v_fid);
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  herr_t rc = H5Fclose((hid_t)Int64_val(v_fid));
  pthread_mutex_unlock(&atome_h5_mutex);
  if (rc < 0) caml_failwith("H5Fclose failed");
  CAMLreturn(Val_unit);
}

CAMLprim value caml_atome_h5_write_f64(value v_fid, value v_path, value v_dims, value v_ba) {
  CAMLparam4(v_fid, v_path, v_dims, v_ba);
  int ndims = 0;
  hsize_t hdims[16];
  size_t expected = 0;
  if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
    fail_with_path("H5Dwrite (f64 dims)", v_path);
  }
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) fail_with_path("strdup (f64)", v_path);
  hid_t fid = (hid_t)Int64_val(v_fid);
  struct caml_ba_array *ba = Caml_ba_array_val(v_ba);
  void *data = ba->data;
  size_t len = (size_t)ba->dim[0];
  int rc = write_dataset_unlocked(
      fid, path_dup, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, ndims, hdims, expected, data, len);
  free(path_dup);
  if (rc < 0) fail_with_path("H5Dwrite (f64)", v_path);
  CAMLreturn(Val_unit);
}

/* Write a flat OCaml [float array] directly to HDF5 without creating an intermediate
   Bigarray, releasing the OCaml runtime lock across the HDF5 I/O call. */
CAMLprim value caml_atome_h5_write_f64_array(value v_fid, value v_path, value v_dims, value v_arr) {
  CAMLparam4(v_fid, v_path, v_dims, v_arr);
  int ndims = 0;
  hsize_t hdims[16];
  size_t expected = 0;
  if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
    fail_with_path("H5Dwrite (f64 array dims)", v_path);
  }
  size_t len = 0;
  double *buf = NULL;
  if (Wosize_val(v_arr) > 0) {
    if (Tag_val(v_arr) == Double_array_tag) {
      len = (size_t)(Wosize_val(v_arr) / Double_wosize);
      if (len != expected) fail_with_path("H5Dwrite (f64 array len)", v_path);
      buf = (double *)malloc(len * sizeof(double));
      if (!buf) fail_with_path("malloc (f64 array)", v_path);
      memcpy(buf, (const void *)v_arr, len * sizeof(double));
    } else {
      len = (size_t)Wosize_val(v_arr);
      if (len != expected) fail_with_path("H5Dwrite (f64 array len)", v_path);
      buf = (double *)malloc(len * sizeof(double));
      if (!buf) fail_with_path("malloc (f64 array)", v_path);
      for (size_t i = 0; i < len; i++) {
        buf[i] = Double_val(Field(v_arr, (mlsize_t)i));
      }
    }
  }
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) {
    free(buf);
    fail_with_path("strdup (f64 array)", v_path);
  }
  hid_t fid = (hid_t)Int64_val(v_fid);
  int rc = write_dataset_unlocked(
      fid, path_dup, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, ndims, hdims, expected, buf, len);
  free(path_dup);
  free(buf);
  if (rc < 0) fail_with_path("H5Dwrite (f64 array)", v_path);
  CAMLreturn(Val_unit);
}

CAMLprim value caml_atome_h5_write_u32(value v_fid, value v_path, value v_dims, value v_ba) {
  CAMLparam4(v_fid, v_path, v_dims, v_ba);
  int ndims = 0;
  hsize_t hdims[16];
  size_t expected = 0;
  if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
    fail_with_path("H5Dwrite (u32 dims)", v_path);
  }
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) fail_with_path("strdup (u32)", v_path);
  hid_t fid = (hid_t)Int64_val(v_fid);
  struct caml_ba_array *ba = Caml_ba_array_val(v_ba);
  void *data = ba->data;
  size_t len = (size_t)ba->dim[0];
  int rc = write_dataset_unlocked(
      fid, path_dup, H5T_STD_U32LE, H5T_NATIVE_UINT32, ndims, hdims, expected, data, len);
  free(path_dup);
  if (rc < 0) fail_with_path("H5Dwrite (u32)", v_path);
  CAMLreturn(Val_unit);
}

CAMLprim value caml_atome_h5_write_i32(value v_fid, value v_path, value v_dims, value v_ba) {
  CAMLparam4(v_fid, v_path, v_dims, v_ba);
  int ndims = 0;
  hsize_t hdims[16];
  size_t expected = 0;
  if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
    fail_with_path("H5Dwrite (i32 dims)", v_path);
  }
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) fail_with_path("strdup (i32)", v_path);
  hid_t fid = (hid_t)Int64_val(v_fid);
  struct caml_ba_array *ba = Caml_ba_array_val(v_ba);
  void *data = ba->data;
  size_t len = (size_t)ba->dim[0];
  int rc = write_dataset_unlocked(
      fid, path_dup, H5T_STD_I32LE, H5T_NATIVE_INT32, ndims, hdims, expected, data, len);
  free(path_dup);
  if (rc < 0) fail_with_path("H5Dwrite (i32)", v_path);
  CAMLreturn(Val_unit);
}

CAMLprim value caml_atome_h5_write_u8(value v_fid, value v_path, value v_dims, value v_ba) {
  CAMLparam4(v_fid, v_path, v_dims, v_ba);
  int ndims = 0;
  hsize_t hdims[16];
  size_t expected = 0;
  if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
    fail_with_path("H5Dwrite (u8 dims)", v_path);
  }
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) fail_with_path("strdup (u8)", v_path);
  hid_t fid = (hid_t)Int64_val(v_fid);
  struct caml_ba_array *ba = Caml_ba_array_val(v_ba);
  void *data = ba->data;
  size_t len = (size_t)ba->dim[0];
  int rc = write_dataset_unlocked(
      fid, path_dup, H5T_STD_U8LE, H5T_NATIVE_UINT8, ndims, hdims, expected, data, len);
  free(path_dup);
  if (rc < 0) fail_with_path("H5Dwrite (u8)", v_path);
  CAMLreturn(Val_unit);
}

CAMLprim value caml_atome_h5_write_strings(value v_fid, value v_path, value v_dims, value v_strs) {
  CAMLparam4(v_fid, v_path, v_dims, v_strs);
  int ndims = 0;
  hsize_t hdims[16];
  size_t expected = 0;
  if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
    fail_with_path("H5Dwrite (str dims)", v_path);
  }
  mlsize_t n = Wosize_val(v_strs);
  size_t max_len = 1;
  for (mlsize_t i = 0; i < n; i++) {
    size_t l = caml_string_length(Field(v_strs, i)) + 1;
    if (l > max_len) max_len = l;
  }
  if (n > 0 && (size_t)n > SIZE_MAX / max_len) {
    fail_with_path("overflow (write_strings)", v_path);
  }
  char *buf = (char *)calloc(n > 0 ? (size_t)n : 1, max_len);
  if (!buf) fail_with_path("calloc (write_strings)", v_path);
  for (mlsize_t i = 0; i < n; i++) {
    const char *s = String_val(Field(v_strs, i));
    size_t l = caml_string_length(Field(v_strs, i));
    memcpy(buf + ((size_t)i * max_len), s, l);
  }
  char *path_dup = strdup(String_val(v_path));
  if (!path_dup) {
    free(buf);
    fail_with_path("strdup (write_strings)", v_path);
  }
  hid_t fid = (hid_t)Int64_val(v_fid);

  caml_release_runtime_system();
  pthread_mutex_lock(&atome_h5_mutex);
  silence_h5_errors_locked();
  int rc = -1;
  hid_t str_type = H5Tcopy(H5T_C_S1);
  if (str_type >= 0) {
    if (H5Tset_size(str_type, max_len) >= 0 && H5Tset_strpad(str_type, H5T_STR_NULLTERM) >= 0) {
      rc = write_dataset_c(fid, path_dup, str_type, str_type, ndims, hdims, expected, buf, (size_t)n);
    }
    H5Tclose(str_type);
  }
  pthread_mutex_unlock(&atome_h5_mutex);
  caml_acquire_runtime_system();
  free(path_dup);
  free(buf);
  if (rc < 0) fail_with_path("H5Dwrite (str)", v_path);
  CAMLreturn(Val_unit);
}
