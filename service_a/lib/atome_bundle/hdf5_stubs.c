/* HDF5 C23 FFI stubs for Atome Service A.
 *
 * Threading & GC invariant:
 * - libhdf5 is not guaranteed thread-safe across builds, so all H5* calls
 * serialize under [atome_h5_mutex].
 * - Whenever a stub performs blocking HDF5 I/O, OCaml inputs are copied out of
 * the managed heap first, then [caml_release_runtime_system()] is called
 * before acquiring [atome_h5_mutex] to prevent lock-order deadlocks with OCaml
 * stop-the-world GC.
 * - Object creation timestamps are disabled via [untimed_create_plist] so
 * identical bundle inputs produce byte-identical HDF5 files and SHA-256
 * digests.
 *
 * Type conventions:
 * - Fixed-width numeric types ([int32_t], [uint32_t], [int64_t], and the
 * project-scoped binary64 alias [atome_f64]) are used throughout instead of
 * C's platform-sized keywords ([int], [double]).
 * - Raw data slabs and string payloads use [uint8_t] bytes; [char *] is
 * restricted to NUL-terminated C-string FFI boundaries required by libc, HDF5,
 * and OCaml runtime.
 */

#define _POSIX_C_SOURCE 200809L
#define H5_USE_200_API 1

// ocaml
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>

// hdf5
#include <hdf5.h>

// std
#include <float.h>
#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


// - Constants & ABI Assertions                                            - //

// IEEE 754 binary64, the layout of OCaml [float] and float64 Bigarrays. C23
// has no [float64_t] (only the optional Annex H [_Float64]), so the alias is
// project-scoped rather than relying on a non-standard library name.
typedef double atome_f64;

static_assert(sizeof(atome_f64) == 8U && DBL_MANT_DIG == 53,
              "IEEE 754 binary64 expected");
static_assert(sizeof(uint8_t) == sizeof(unsigned char)
                  && alignof(uint8_t) == 1U,
              "uint8_t must match OCaml Bytes_val byte layout");

// Stack bound on HDF5 tensor rank (avoids heap-allocating tiny hsize_t[]).
constexpr int32_t ATOME_H5_MAX_DIMS = 16;

// Diagnostic message buffer sized safely below typical path+op error lengths.
constexpr size_t ATOME_H5_ERR_CAP = 512U;


// - Threading & Error Helpers                                             - //

// Global mutex serializing libhdf5 calls (libhdf5 may be non-threadsafe).
static pthread_mutex_t atome_h5_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Suppress libhdf5's noisy default stderr stack traces (e.g. on missing
 * H5Lexists probes); called lazily once under [atome_h5_mutex]. */
static void silence_h5_errors_locked(void)
{
    static bool silenced = false;
    if (!silenced) {
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
        silenced = true;
    }
}

/* Raise OCaml Failure; caller must ensure no C-heap buffers remain live across
 * longjmp. */
[[noreturn]] static void fail_with_path(const char* op, const char* path)
{
    char buf[ATOME_H5_ERR_CAP];
    snprintf(
        buf, sizeof(buf), "%s failed for '%s'", op, path ? path : "<null>");
    caml_failwith(buf);
}

/* Same as [fail_with_path], freeing [path_dup] before [caml_failwith]
 * longjmps. */
[[noreturn]] static void fail_op_free(const char* op, char* path_dup)
{
    char buf[ATOME_H5_ERR_CAP];
    snprintf(buf,
             sizeof(buf),
             "%s failed for '%s'",
             op,
             path_dup ? path_dup : "<null>");
    free(path_dup);
    caml_failwith(buf);
}

/* Duplicate an OCaml string as a NUL-terminated C string so the OCaml runtime
 * lock can be released before entering HDF5. Caller owns the returned pointer.
 */
static char* dup_caml_cstr(value v_str)
{
    const mlsize_t len  = caml_string_length(v_str);
    char*          copy = malloc((size_t)len + 1U);
    if (!copy)
        return nullptr;
    if (len > 0U) {
        memcpy(copy, Bytes_val(v_str), (size_t)len);
    }
    copy[len] = '\0';
    return copy;
}


// - HDF5 Paths & Deterministic Property Lists                             - //

/* Property list of class [cls] with object time tracking disabled, or
 * H5P_DEFAULT. */
static hid_t untimed_create_plist(hid_t cls)
{
    const hid_t pl = H5Pcreate(cls);
    if (pl < 0)
        return H5P_DEFAULT;
    if (H5Pset_obj_track_times(pl, 0) < 0) {
        H5Pclose(pl);
        return H5P_DEFAULT;
    }
    return pl;
}

/* Clear H5P_DEFAULT-safe property list returned by [untimed_create_plist]. */
static void close_plist(hid_t pl)
{
    if (pl != H5P_DEFAULT)
        H5Pclose(pl);
}

/* Create any missing intermediate HDF5 groups along [dset_path]. Returns 0 or
 * -1. */
static int32_t ensure_parent_groups(hid_t fid, const char* dset_path)
{
    if (!dset_path || dset_path[0] != '/')
        return -1;
    const char* last_slash = strrchr(dset_path, '/');
    if (!last_slash || last_slash == dset_path)
        return 0;

    const size_t dir_len = (size_t)(last_slash - dset_path);
    char*        buf     = malloc(dir_len + 1U);
    if (!buf)
        return -1;

    size_t      pos = 0U;
    const char* p   = dset_path + 1;
    while (p < last_slash) {
        const char*  slash   = memchr(p, '/', (size_t)(last_slash - p));
        const size_t seg_len = slash ? (size_t)(slash - p)
                                     : (size_t)(last_slash - p);
        if (seg_len == 0U) {
            p++;
            continue;
        }
        buf[pos++] = '/';
        memcpy(buf + pos, p, seg_len);
        pos += seg_len;
        buf[pos] = '\0';

        const htri_t ex = H5Lexists(fid, buf, H5P_DEFAULT);
        if (ex < 0) {
            free(buf);
            return -1;
        }
        if (ex == 0) {
            const hid_t gcpl = untimed_create_plist(H5P_GROUP_CREATE);
            const hid_t g    = H5Gcreate2(
                fid, buf, H5P_DEFAULT, gcpl, H5P_DEFAULT);
            close_plist(gcpl);
            if (g < 0) {
                free(buf);
                return -1;
            }
            H5Gclose(g);
        }
        p += seg_len;
        if (slash)
            p++;
    }
    free(buf);
    return 0;
}


// - Dataset Write Helpers                                                 - //

/* Extract and validate OCaml int-array shape into HDF5 [hdims] and total
 * count. */
static int32_t extract_dims(value    v_dims,
                            int32_t* out_ndims,
                            hsize_t  hdims[ATOME_H5_MAX_DIMS],
                            size_t*  out_expected)
{
    const mlsize_t ndims_u = Wosize_val(v_dims);
    if (ndims_u > (mlsize_t)ATOME_H5_MAX_DIMS)
        return -1;
    const int32_t ndims    = (int32_t)ndims_u;
    size_t        expected = 1U;
    for (int32_t i = 0; i < ndims; i++) {
        const intnat d = Long_val(Field(v_dims, (mlsize_t)i));
        if (d < 0)
            return -1;
        hdims[i] = (hsize_t)d;
        if (d == 0) {
            expected = 0U;
        } else if (expected > 0U && (size_t)d > SIZE_MAX / expected) {
            return -1;
        } else {
            expected *= (size_t)d;
        }
    }
    *out_ndims    = ndims;
    *out_expected = expected;
    return 0;
}

/* Create parent groups, create untimed dataset (scalar when ndims==0), and
 * write. */
static int32_t write_dataset_c(hid_t         fid,
                               const char*   path,
                               hid_t         file_type,
                               hid_t         mem_type,
                               int32_t       ndims,
                               const hsize_t hdims[ATOME_H5_MAX_DIMS],
                               size_t        expected,
                               const void*   data,
                               size_t        data_len)
{
    if (expected != data_len)
        return -1;
    if (ensure_parent_groups(fid, path) < 0)
        return -1;

    const hid_t space = (ndims == 0) ? H5Screate(H5S_SCALAR)
                                     : H5Screate_simple(ndims, hdims, nullptr);
    if (space < 0)
        return -1;
    const hid_t dcpl = untimed_create_plist(H5P_DATASET_CREATE);
    const hid_t dset = H5Dcreate2(
        fid, path, file_type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    close_plist(dcpl);
    if (dset < 0) {
        H5Sclose(space);
        return -1;
    }
    herr_t st = 0;
    if (expected > 0U) {
        st = H5Dwrite(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    }
    H5Dclose(dset);
    H5Sclose(space);
    return (st < 0) ? -1 : 0;
}

/* Serialize HDF5 write outside the OCaml runtime lock so GC never stalls on
 * I/O. */
static int32_t write_dataset_unlocked(hid_t         fid,
                                      const char*   path_dup,
                                      hid_t         file_type,
                                      hid_t         mem_type,
                                      int32_t       ndims,
                                      const hsize_t hdims[ATOME_H5_MAX_DIMS],
                                      size_t        expected,
                                      const void*   data,
                                      size_t        data_len)
{
    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const int32_t rc = write_dataset_c(fid,
                                       path_dup,
                                       file_type,
                                       mem_type,
                                       ndims,
                                       hdims,
                                       expected,
                                       data,
                                       data_len);
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();
    return rc;
}

/* Shared C entry point for Bigarray1 dataset writes; extracts [ba->data]
 * before releasing the runtime lock. */
static value write_ba_dataset(value       v_fid,
                              value       v_path,
                              value       v_dims,
                              value       v_ba,
                              hid_t       file_type,
                              hid_t       mem_type,
                              const char* op_name)
{
    CAMLparam4(v_fid, v_path, v_dims, v_ba);
    int32_t ndims                    = 0;
    hsize_t hdims[ATOME_H5_MAX_DIMS] = {};
    size_t  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
        fail_with_path(op_name, String_val(v_path));
    }
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (path)", String_val(v_path));

    const hid_t                 fid  = (hid_t)Int64_val(v_fid);
    const struct caml_ba_array* ba   = Caml_ba_array_val(v_ba);
    const void*                 data = ba->data;
    const size_t                len  = (size_t)ba->dim[0];
    const int32_t               rc   = write_dataset_unlocked(
        fid, path_dup, file_type, mem_type, ndims, hdims, expected, data, len);
    if (rc < 0)
        fail_op_free(op_name, path_dup);

    free(path_dup);
    CAMLreturn(Val_unit);
}


// - Numeric & String Read Helpers                                         - //

/* Read a numeric HDF5 dataset into a temporary C-heap buffer [*out_buf].
 * Caveat: C-heap staging avoids calling OCaml Bigarray allocation while the
 * runtime lock is released or holding [atome_h5_mutex] while OCaml GC could
 * run. */
static const char*
read_numeric_dataset_unlocked(hid_t       fid,
                              const char* path_dup,
                              hid_t       mem_type,
                              size_t      elem_size,
                              bool        with_dims,
                              int32_t*    out_ndims,
                              hsize_t     out_hdims[ATOME_H5_MAX_DIMS],
                              hssize_t*   out_npts,
                              void**      out_buf)
{
    int32_t     ndims                    = 0;
    hsize_t     hdims[ATOME_H5_MAX_DIMS] = {};
    hssize_t    npts                     = 0;
    void*       tmp                      = nullptr;
    const char* err_op                   = nullptr;

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();

    const hid_t dset = H5Dopen2(fid, path_dup, H5P_DEFAULT);
    if (dset < 0) {
        err_op = "H5Dopen2";
    } else {
        const hid_t space = H5Dget_space(dset);
        if (space < 0) {
            err_op = "H5Dget_space";
        } else {
            if (with_dims) {
                const int32_t raw_ndims = (int32_t)
                    H5Sget_simple_extent_ndims(space);
                if (raw_ndims < 0 || raw_ndims > ATOME_H5_MAX_DIMS) {
                    err_op = "H5Sget_simple_extent_ndims";
                } else {
                    ndims = raw_ndims;
                    if (ndims > 0
                        && H5Sget_simple_extent_dims(space, hdims, nullptr)
                               < 0) {
                        err_op = "H5Sget_simple_extent_dims";
                    }
                }
            }
            if (!err_op) {
                npts = H5Sget_simple_extent_npoints(space);
                if (npts < 0 || (size_t)npts > SIZE_MAX / elem_size) {
                    err_op = "H5Sget_simple_extent_npoints";
                } else if (npts > 0) {
                    tmp = malloc((size_t)npts * elem_size);
                    if (!tmp) {
                        err_op = "malloc";
                    } else if (H5Dread(dset,
                                       mem_type,
                                       H5S_ALL,
                                       H5S_ALL,
                                       H5P_DEFAULT,
                                       tmp)
                               < 0) {
                        free(tmp);
                        tmp    = nullptr;
                        err_op = "H5Dread";
                    }
                }
            }
            H5Sclose(space);
        }
        H5Dclose(dset);
    }

    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (err_op)
        return err_op;
    if (with_dims && out_ndims && out_hdims) {
        *out_ndims = ndims;
        memcpy(out_hdims, hdims, sizeof(hdims));
    }
    *out_npts = npts;
    *out_buf  = tmp;
    return nullptr;
}

/* Walk every path prefix to verify existence without triggering HDF5 error
 * output. Returns 1 if all segments exist, 0 if any is absent, -1 on error. */
static int32_t path_exists_rec(hid_t fid, const char* path)
{
    if (fid < 0 || !path || path[0] != '/')
        return -1;
    const char* p = path + 1;
    if (*p == '\0')
        return 1;

    const size_t len = strlen(path);
    char*        buf = malloc(len + 1U);
    if (!buf)
        return -1;

    size_t pos = 0U;
    while (*p != '\0') {
        const char*  slash   = strchr(p, '/');
        const size_t seg_len = slash ? (size_t)(slash - p) : strlen(p);
        if (seg_len == 0U) {
            p++;
            continue;
        }
        buf[pos++] = '/';
        memcpy(buf + pos, p, seg_len);
        pos += seg_len;
        buf[pos] = '\0';

        const htri_t ex = H5Lexists(fid, buf, H5P_DEFAULT);
        if (ex <= 0) {
            free(buf);
            return (ex < 0) ? -1 : 0;
        }
        p += seg_len;
        if (slash)
            p++;
    }
    free(buf);
    return 1;
}

/* Copy variable-length HDF5 strings out into C-owned byte slices while holding
 * lock. */
static const char* read_vlen_strings_locked(
    hid_t dset, hid_t space, hssize_t npts, uint8_t** copies, size_t* lens)
{
    const hid_t mtype = H5Tcopy(H5T_C_S1);
    if (mtype < 0 || H5Tset_size(mtype, H5T_VARIABLE) < 0) {
        if (mtype >= 0)
            H5Tclose(mtype);
        return "H5Tset_size(H5T_VARIABLE)";
    }
    char** rbuf = calloc((size_t)npts, sizeof(*rbuf));
    if (!rbuf) {
        H5Tclose(mtype);
        return "calloc (vlen str)";
    }
    const char* err_op = nullptr;
    if (H5Dread(dset, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, rbuf) < 0) {
        err_op = "H5Dread (vlen str)";
    } else {
        for (hssize_t i = 0; i < npts; i++) {
            const char*  src = rbuf[i] ? rbuf[i] : "";
            const size_t sl  = strlen(src);
            if (sl > 0U) {
                copies[i] = malloc(sl);
                if (!copies[i]) {
                    err_op = "malloc (vlen str copy)";
                    break;
                }
                memcpy(copies[i], src, sl);
            }
            lens[i] = sl;
        }
#if H5_VERSION_GE(1, 12, 0)
        H5Treclaim(mtype, space, H5P_DEFAULT, rbuf);
#else
        H5Dvlen_reclaim(mtype, space, H5P_DEFAULT, rbuf);
#endif
    }
    free(rbuf);
    H5Tclose(mtype);
    return err_op;
}

/* Copy fixed-width HDF5 string slab into C-owned byte slices while holding
 * lock. */
static const char* read_fixed_strings_locked(
    hid_t dset, hid_t ftype, hssize_t npts, uint8_t** copies, size_t* lens)
{
    const size_t slen = H5Tget_size(ftype);
    if (slen == 0U || (size_t)npts > SIZE_MAX / slen) {
        return "H5Tget_size == 0";
    }
    uint8_t* rbuf = calloc((size_t)npts, slen);
    if (!rbuf)
        return "calloc (fixed str)";

    const char* err_op = nullptr;
    if (H5Dread(dset, ftype, H5S_ALL, H5S_ALL, H5P_DEFAULT, rbuf) < 0) {
        err_op = "H5Dread (fixed str)";
    } else {
        for (hssize_t i = 0; i < npts; i++) {
            const uint8_t* item   = rbuf + ((size_t)i * slen);
            const uint8_t* nul    = memchr(item, '\0', slen);
            const size_t   actual = nul ? (size_t)(nul - item) : slen;
            if (actual > 0U) {
                copies[i] = malloc(actual);
                if (!copies[i]) {
                    err_op = "malloc (fixed str copy)";
                    break;
                }
                memcpy(copies[i], item, actual);
            }
            lens[i] = actual;
        }
    }
    free(rbuf);
    return err_op;
}

/* Dispatch variable-length vs fixed-width HDF5 string read while mutex is
 * held. */
static const char* read_strings_locked(hid_t      dset,
                                       hid_t      space,
                                       hid_t      ftype,
                                       hssize_t*  out_npts,
                                       uint8_t*** out_copies,
                                       size_t**   out_lens)
{
    const hssize_t npts = H5Sget_simple_extent_npoints(space);
    if (npts < 0 || (size_t)npts > SIZE_MAX / sizeof(uint8_t*)) {
        return "H5Sget_simple_extent_npoints (str)";
    }
    *out_npts = npts;
    if (npts == 0)
        return nullptr;

    if (H5Tget_class(ftype) != H5T_STRING) {
        return "H5Tget_class != H5T_STRING";
    }
    const htri_t is_vlen = H5Tis_variable_str(ftype);
    if (is_vlen < 0) {
        return "H5Tis_variable_str (str)";
    }

    uint8_t** copies = calloc((size_t)npts, sizeof(*copies));
    size_t*   lens   = calloc((size_t)npts, sizeof(*lens));
    if (!copies || !lens) {
        free(copies);
        free(lens);
        return "calloc (str copies)";
    }
    const char* err_op =
        (is_vlen > 0)
            ? read_vlen_strings_locked(dset, space, npts, copies, lens)
            : read_fixed_strings_locked(dset, ftype, npts, copies, lens);
    if (err_op) {
        for (hssize_t i = 0; i < npts; i++)
            free(copies[i]);
        free(copies);
        free(lens);
        return err_op;
    }
    *out_copies = copies;
    *out_lens   = lens;
    return nullptr;
}


// - OCaml File & Probe Primitives                                         - //

/* Return linked libhdf5 version string "MAJOR.MINOR.RELEASE". */
CAMLprim value caml_atome_h5_libversion(value v_unit)
{
    CAMLparam1(v_unit);
    uint32_t maj = 0U;
    uint32_t min = 0U;
    uint32_t rel = 0U;
    // Same lock order as every other stub: runtime released before the mutex.
    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const herr_t rc = H5get_libversion(&maj, &min, &rel);
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();
    if (rc < 0) {
        caml_failwith("H5get_libversion failed");
    }
    char buf[64];
    snprintf(
        buf, sizeof(buf), "%" PRIu32 ".%" PRIu32 ".%" PRIu32, maj, min, rel);
    CAMLreturn(caml_copy_string(buf));
}

/* Open an HDF5 file read-only; returns opaque [hid_t] boxed as OCaml [int64].
 */
CAMLprim value caml_atome_h5_open_readonly(value v_path)
{
    CAMLparam1(v_path);
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (H5Fopen)", String_val(v_path));

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const hid_t fid = H5Fopen(path_dup, H5F_ACC_RDONLY, H5P_DEFAULT);
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (fid < 0)
        fail_op_free("H5Fopen", path_dup);
    free(path_dup);
    CAMLreturn(caml_copy_int64((int64_t)fid));
}

/* Return [true] iff every prefix component of [v_path] resolves in HDF5 file
 * [v_fid]. */
CAMLprim value caml_atome_h5_exists(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (H5Lexists)", String_val(v_path));
    const hid_t fid = (hid_t)Int64_val(v_fid);

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const int32_t rc = path_exists_rec(fid, path_dup);
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (rc < 0)
        fail_op_free("H5Lexists", path_dup);
    free(path_dup);
    CAMLreturn(Val_bool(rc > 0));
}


// - OCaml Read Primitives                                                 - //

/* Read float64 dataset as [(dims, flat_bigarray)] with OCaml int-array shape.
 */
CAMLprim value caml_atome_h5_read_f64_shaped(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal3(v_dims, v_ba, v_pair);
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (f64 read)", String_val(v_path));

    int32_t     ndims                    = 0;
    hsize_t     hdims[ATOME_H5_MAX_DIMS] = {};
    hssize_t    npts                     = 0;
    void*       raw                      = nullptr;
    const char* err_op = read_numeric_dataset_unlocked((hid_t)Int64_val(v_fid),
                                                       path_dup,
                                                       H5T_NATIVE_DOUBLE,
                                                       sizeof(atome_f64),
                                                       true,
                                                       &ndims,
                                                       hdims,
                                                       &npts,
                                                       &raw);
    if (err_op)
        fail_op_free(err_op, path_dup);
    free(path_dup);

    atome_f64* tmp = raw;
    v_dims = (ndims == 0) ? Atom(0) : caml_alloc_tuple((mlsize_t)ndims);
    for (int32_t i = 0; i < ndims; i++) {
        Store_field(v_dims, (mlsize_t)i, Val_long((intnat)hdims[i]));
    }
    intnat ba_dims[1] = {(intnat)npts};
    v_ba              = caml_ba_alloc(CAML_BA_FLOAT64 | CAML_BA_C_LAYOUT,
                                      1,
                                      nullptr,
                                      ba_dims);
    if (npts > 0 && tmp) {
        memcpy(Caml_ba_array_val(v_ba)->data,
               tmp,
               (size_t)npts * sizeof(atome_f64));
    }
    free(tmp);
    v_pair = caml_alloc_tuple(2);
    Store_field(v_pair, 0, v_dims);
    Store_field(v_pair, 1, v_ba);
    CAMLreturn(v_pair);
}

/* Read float64 dataset as a flat 1D Bigarray, discarding shape metadata. */
CAMLprim value caml_atome_h5_read_f64_flat(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal1(v_pair);
    v_pair = caml_atome_h5_read_f64_shaped(v_fid, v_path);
    CAMLreturn(Field(v_pair, 1));
}

/* Read int64 dataset as a flat 1D Bigarray. */
CAMLprim value caml_atome_h5_read_i64_flat(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal1(v_ba);
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (i64 read)", String_val(v_path));

    hssize_t    npts   = 0;
    void*       raw    = nullptr;
    const char* err_op = read_numeric_dataset_unlocked((hid_t)Int64_val(v_fid),
                                                       path_dup,
                                                       H5T_NATIVE_INT64,
                                                       sizeof(int64_t),
                                                       false,
                                                       nullptr,
                                                       nullptr,
                                                       &npts,
                                                       &raw);
    if (err_op)
        fail_op_free(err_op, path_dup);
    free(path_dup);

    int64_t* tmp        = raw;
    intnat   ba_dims[1] = {(intnat)npts};
    v_ba                = caml_ba_alloc(CAML_BA_INT64 | CAML_BA_C_LAYOUT,
                                        1,
                                        nullptr,
                                        ba_dims);
    if (npts > 0 && tmp) {
        memcpy(Caml_ba_array_val(v_ba)->data,
               tmp,
               (size_t)npts * sizeof(int64_t));
    }
    free(tmp);
    CAMLreturn(v_ba);
}

/* Read 1D HDF5 string dataset (variable or fixed-width) into OCaml [string
 * array]. */
CAMLprim value caml_atome_h5_read_strings(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal2(v_arr, v_str);
    hssize_t    npts     = 0;
    uint8_t**   copies   = nullptr;
    size_t*     lens     = nullptr;
    const char* err_op   = nullptr;
    char*       path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (str read)", String_val(v_path));
    const hid_t fid = (hid_t)Int64_val(v_fid);

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const hid_t dset = H5Dopen2(fid, path_dup, H5P_DEFAULT);
    if (dset < 0) {
        err_op = "H5Dopen2 (str)";
    } else {
        const hid_t space = H5Dget_space(dset);
        if (space < 0) {
            err_op = "H5Dget_space (str)";
        } else {
            const hid_t ftype = H5Dget_type(dset);
            if (ftype < 0) {
                err_op = "H5Dget_type (str)";
            } else {
                err_op = read_strings_locked(
                    dset, space, ftype, &npts, &copies, &lens);
                H5Tclose(ftype);
            }
            H5Sclose(space);
        }
        H5Dclose(dset);
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (err_op)
        fail_op_free(err_op, path_dup);
    free(path_dup);

    if (npts == 0) {
        CAMLreturn(Atom(0));
    }

    /* GC safety: fill every slot with immediate Val_unit before allocating
     * strings. */
    v_arr = caml_alloc((mlsize_t)npts, 0);
    for (hssize_t i = 0; i < npts; i++) {
        Store_field(v_arr, (mlsize_t)i, Val_unit);
    }
    for (hssize_t i = 0; i < npts; i++) {
        v_str = caml_alloc_string((mlsize_t)lens[i]);
        if (lens[i] > 0U && copies[i]) {
            memcpy(Bytes_val(v_str), copies[i], lens[i]);
        }
        Store_field(v_arr, (mlsize_t)i, v_str);
        free(copies[i]);
        copies[i] = nullptr;
    }
    free(copies);
    free(lens);
    CAMLreturn(v_arr);
}

/* Create/truncate an HDF5 file with deterministic untimed root properties. */
CAMLprim value caml_atome_h5_create(value v_path)
{
    CAMLparam1(v_path);
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup)
        fail_with_path("malloc (H5Fcreate)", String_val(v_path));

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const hid_t fcpl = untimed_create_plist(H5P_FILE_CREATE);
    const hid_t fid  = H5Fcreate(path_dup, H5F_ACC_TRUNC, fcpl, H5P_DEFAULT);
    close_plist(fcpl);
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (fid < 0)
        fail_op_free("H5Fcreate", path_dup);
    free(path_dup);
    CAMLreturn(caml_copy_int64((int64_t)fid));
}

/* Close HDF5 file handle [v_fid]. */
CAMLprim value caml_atome_h5_close(value v_fid)
{
    CAMLparam1(v_fid);
    const hid_t fid = (hid_t)Int64_val(v_fid);

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const herr_t rc = H5Fclose(fid);
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (rc < 0)
        caml_failwith("H5Fclose failed");
    CAMLreturn(Val_unit);
}


// - OCaml Write Primitives                                                - //

/* Write a flat OCaml [float array] directly to HDF5 without an intermediate
 * Bigarray. OCaml unboxed float arrays have [Double_array_tag] with contiguous
 * [atome_f64] words, allowing a single [memcpy] while the runtime lock is
 * held. */
CAMLprim value caml_atome_h5_write_f64_array(value v_fid,
                                             value v_path,
                                             value v_dims,
                                             value v_arr)
{
    CAMLparam4(v_fid, v_path, v_dims, v_arr);
    int32_t ndims                    = 0;
    hsize_t hdims[ATOME_H5_MAX_DIMS] = {};
    size_t  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
        fail_with_path("H5Dwrite (f64 array dims)", String_val(v_path));
    }

    size_t     len = 0U;
    atome_f64* buf = nullptr;
    if (Wosize_val(v_arr) > 0U) {
        if (Tag_val(v_arr) == Double_array_tag) {
            len = (size_t)(Wosize_val(v_arr) / Double_wosize);
            if (len != expected)
                fail_with_path("H5Dwrite (f64 array len)", String_val(v_path));
            buf = malloc(len * sizeof(*buf));
            if (!buf)
                fail_with_path("malloc (f64 array)", String_val(v_path));
            memcpy(buf, (const void*)Bp_val(v_arr), len * sizeof(*buf));
        } else {
            len = (size_t)Wosize_val(v_arr);
            if (len != expected)
                fail_with_path("H5Dwrite (f64 array len)", String_val(v_path));
            buf = malloc(len * sizeof(*buf));
            if (!buf)
                fail_with_path("malloc (f64 array)", String_val(v_path));
            for (size_t i = 0U; i < len; i++) {
                buf[i] = (atome_f64)Double_val(Field(v_arr, (mlsize_t)i));
            }
        }
    }

    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (f64 array path)", String_val(v_path));
    }
    const int32_t rc = write_dataset_unlocked((hid_t)Int64_val(v_fid),
                                              path_dup,
                                              H5T_IEEE_F64LE,
                                              H5T_NATIVE_DOUBLE,
                                              ndims,
                                              hdims,
                                              expected,
                                              buf,
                                              len);
    free(buf);
    if (rc < 0)
        fail_op_free("H5Dwrite (f64 array)", path_dup);
    free(path_dup);
    CAMLreturn(Val_unit);
}

/* Write uint32-in-int32 Bigarray dataset as [H5T_STD_U32LE]. */
CAMLprim value caml_atome_h5_write_u32(value v_fid,
                                       value v_path,
                                       value v_dims,
                                       value v_ba)
{
    return write_ba_dataset(v_fid,
                            v_path,
                            v_dims,
                            v_ba,
                            H5T_STD_U32LE,
                            H5T_NATIVE_UINT32,
                            "H5Dwrite (u32)");
}

/* Write int32 Bigarray dataset as [H5T_STD_I32LE]. */
CAMLprim value caml_atome_h5_write_i32(value v_fid,
                                       value v_path,
                                       value v_dims,
                                       value v_ba)
{
    return write_ba_dataset(v_fid,
                            v_path,
                            v_dims,
                            v_ba,
                            H5T_STD_I32LE,
                            H5T_NATIVE_INT32,
                            "H5Dwrite (i32)");
}

/* Write uint8 Bigarray dataset as [H5T_STD_U8LE]. */
CAMLprim value caml_atome_h5_write_u8(value v_fid,
                                      value v_path,
                                      value v_dims,
                                      value v_ba)
{
    return write_ba_dataset(v_fid,
                            v_path,
                            v_dims,
                            v_ba,
                            H5T_STD_U8LE,
                            H5T_NATIVE_UINT8,
                            "H5Dwrite (u8)");
}

/* Write OCaml [string array] as fixed-width NUL-padded [H5T_C_S1] strings
 * (max_len >= 1 since HDF5 rejects zero-byte string datatypes). */
CAMLprim value caml_atome_h5_write_strings(value v_fid,
                                           value v_path,
                                           value v_dims,
                                           value v_strs)
{
    CAMLparam4(v_fid, v_path, v_dims, v_strs);
    int32_t ndims                    = 0;
    hsize_t hdims[ATOME_H5_MAX_DIMS] = {};
    size_t  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
        fail_with_path("H5Dwrite (str dims)", String_val(v_path));
    }
    const mlsize_t n       = Wosize_val(v_strs);
    size_t         max_len = 1U;
    for (mlsize_t i = 0U; i < n; i++) {
        const size_t l = (size_t)caml_string_length(Field(v_strs, i)) + 1U;
        if (l > max_len)
            max_len = l;
    }
    if (n > 0U && (size_t)n > SIZE_MAX / max_len) {
        fail_with_path("overflow (write_strings)", String_val(v_path));
    }
    uint8_t* buf = calloc(n > 0U ? (size_t)n : 1U, max_len);
    if (!buf)
        fail_with_path("calloc (write_strings)", String_val(v_path));
    for (mlsize_t i = 0U; i < n; i++) {
        const value  v_s = Field(v_strs, i);
        const size_t l   = (size_t)caml_string_length(v_s);
        if (l > 0U) {
            memcpy(buf + ((size_t)i * max_len), Bytes_val(v_s), l);
        }
    }
    char* path_dup = dup_caml_cstr(v_path);
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (write_strings)", String_val(v_path));
    }
    const hid_t fid = (hid_t)Int64_val(v_fid);

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    int32_t     rc       = -1;
    const hid_t str_type = H5Tcopy(H5T_C_S1);
    if (str_type >= 0) {
        if (H5Tset_size(str_type, max_len) >= 0
            && H5Tset_strpad(str_type, H5T_STR_NULLTERM) >= 0) {
            rc = write_dataset_c(fid,
                                 path_dup,
                                 str_type,
                                 str_type,
                                 ndims,
                                 hdims,
                                 expected,
                                 buf,
                                 (size_t)n);
        }
        H5Tclose(str_type);
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    free(buf);
    if (rc < 0)
        fail_op_free("H5Dwrite (str)", path_dup);
    free(path_dup);
    CAMLreturn(Val_unit);
}
