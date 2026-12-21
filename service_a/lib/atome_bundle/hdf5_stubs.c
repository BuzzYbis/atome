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
#include <caml/custom.h>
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

// Maximum byte length of an OCaml string on this architecture.
static const size_t ATOME_MAX_CAML_STRING_LEN = ((size_t)Max_wosize
                                                 * sizeof(value))
                                                - 1U;

// Stack bound on HDF5 tensor rank (avoids heap-allocating tiny hsize_t[]).
constexpr int32_t ATOME_H5_MAX_DIMS = 16;

// Diagnostic message buffer sized safely below typical path+op error lengths.
constexpr size_t ATOME_H5_ERR_CAP = 512U;


// - Threading & Error Helpers                                             - //

// Global mutex serializing libhdf5 calls (libhdf5 may be non-threadsafe).
static pthread_mutex_t atome_h5_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Safe lifecycle-tracked HDF5 file handle stored inside an OCaml custom block.
 * [closed] and [fid] are read/mutated exclusively under [atome_h5_mutex].
 * Because every stub keeps its [v_fid] rooted via [CAMLparam] across the
 * unlocked region, the GC finalizer cannot free the struct while an I/O call
 * is in flight; concurrent [Hdf5.close] serializes behind [atome_h5_mutex]. */
struct atome_h5_handle {
    hid_t fid;
    bool  closed;
};

#define Atome_h5_handle_val(v) (*(struct atome_h5_handle**)Data_custom_val(v))

static void silence_h5_errors_locked(void);

static void finalize_h5_handle(value v)
{
    struct atome_h5_handle* h = Atome_h5_handle_val(v);
    if (!h)
        return;
    /* Lock-order invariant: stubs always release the OCaml runtime lock before
     * acquiring [atome_h5_mutex] and release [atome_h5_mutex] before calling
     * [caml_acquire_runtime_system], so no holder of [atome_h5_mutex] can ever
     * block on STW GC. Acquiring [atome_h5_mutex] here cannot deadlock. */
    pthread_mutex_lock(&atome_h5_mutex);
    if (!h->closed && h->fid >= 0) {
        silence_h5_errors_locked();
        H5Fclose(h->fid);
        h->fid    = H5I_INVALID_HID;
        h->closed = true;
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    free(h);
    Atome_h5_handle_val(v) = nullptr;
}

static struct custom_operations atome_h5_handle_ops = {
    .identifier   = "atome.hdf5.file_handle",
    .finalize     = finalize_h5_handle,
    .compare      = custom_compare_default,
    .hash         = custom_hash_default,
    .serialize    = custom_serialize_default,
    .deserialize  = custom_deserialize_default,
    .compare_ext  = custom_compare_ext_default,
    .fixed_length = custom_fixed_length_default,
};

static value alloc_h5_handle_box(struct atome_h5_handle** out_h)
{
    CAMLparam0();
    CAMLlocal1(v_box);
    struct atome_h5_handle* h = malloc(sizeof(*h));
    if (!h)
        caml_failwith("malloc (H5 handle)");
    h->fid    = H5I_INVALID_HID;
    h->closed = true;
    v_box     = caml_alloc_custom(&atome_h5_handle_ops, sizeof(h), 0, 1);
    Atome_h5_handle_val(v_box) = h;
    *out_h                     = h;
    CAMLreturn(v_box);
}

static struct atome_h5_handle* require_h5_handle(value v_fid, const char* op)
{
    struct atome_h5_handle* h = Atome_h5_handle_val(v_fid);
    if (!h) {
        char buf[ATOME_H5_ERR_CAP];
        snprintf(buf, sizeof(buf), "%s: null HDF5 handle", op);
        caml_failwith(buf);
    }
    return h;
}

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
 * lock can be released before entering HDF5. Rejects embedded NUL bytes to
 * prevent silent path truncation. Caller owns the returned pointer. */
static char* dup_caml_cstr(value v_str, const char* op)
{
    const mlsize_t len = caml_string_length(v_str);
    if (len > 0U && memchr(Bytes_val(v_str), '\0', (size_t)len) != nullptr) {
        char buf[ATOME_H5_ERR_CAP];
        snprintf(buf, sizeof(buf), "%s: path contains embedded NUL byte", op);
        caml_invalid_argument(buf);
    }
    char* copy = malloc((size_t)len + 1U);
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
 * [H5I_INVALID_HID] on failure (never silently falls back to H5P_DEFAULT so
 * byte-identical deterministic HDF5 output cannot be silently violated). */
static hid_t untimed_create_plist(hid_t cls)
{
    const hid_t pl = H5Pcreate(cls);
    if (pl < 0)
        return H5I_INVALID_HID;
    if (H5Pset_obj_track_times(pl, 0) < 0) {
        H5Pclose(pl);
        return H5I_INVALID_HID;
    }
    return pl;
}

/* Close a property list returned by [untimed_create_plist]. */
static void close_plist(hid_t pl)
{
    if (pl >= 0 && pl != H5P_DEFAULT)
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
    char         stack_buf[256];
    char* buf = (dir_len + 1U <= sizeof(stack_buf)) ? stack_buf
                                                    : malloc(dir_len + 1U);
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
            if (buf != stack_buf)
                free(buf);
            return -1;
        }
        if (ex == 0) {
            const hid_t gcpl = untimed_create_plist(H5P_GROUP_CREATE);
            if (gcpl < 0) {
                if (buf != stack_buf)
                    free(buf);
                return -1;
            }
            const hid_t g = H5Gcreate2(
                fid, buf, H5P_DEFAULT, gcpl, H5P_DEFAULT);
            close_plist(gcpl);
            if (g < 0) {
                if (buf != stack_buf)
                    free(buf);
                return -1;
            }
            H5Gclose(g);
        }
        p += seg_len;
        if (slash)
            p++;
    }
    if (buf != stack_buf)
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
    if (dcpl < 0) {
        H5Sclose(space);
        return -1;
    }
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
static int32_t write_dataset_unlocked(struct atome_h5_handle* h,
                                      const char*             path_dup,
                                      hid_t                   file_type,
                                      hid_t                   mem_type,
                                      int32_t                 ndims,
                                      const hsize_t hdims[ATOME_H5_MAX_DIMS],
                                      size_t        expected,
                                      const void*   data,
                                      size_t        data_len)
{
    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    int32_t rc = -1;
    if (!h->closed && h->fid >= 0) {
        rc = write_dataset_c(h->fid,
                             path_dup,
                             file_type,
                             mem_type,
                             ndims,
                             hdims,
                             expected,
                             data,
                             data_len);
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();
    return rc;
}

/* Convert a C-heap [atome_f64] buffer to an OCaml [float array] without
 * Bigarray staging, freeing [tmp]. */
static value caml_f64_array_of_c_buf(atome_f64* tmp, hssize_t npts)
{
    CAMLparam0();
    CAMLlocal2(v_arr, v_item);
    if (npts <= 0 || !tmp) {
        free(tmp);
        CAMLreturn(Atom(0));
    }
    v_arr = caml_alloc_float_array((mlsize_t)npts);
    if (Tag_val(v_arr) == Double_array_tag) {
        memcpy((void*)Bp_val(v_arr), tmp, (size_t)npts * sizeof(atome_f64));
    } else {
        for (hssize_t i = 0; i < npts; i++) {
            Store_field(v_arr, (mlsize_t)i, Val_unit);
        }
        for (hssize_t i = 0; i < npts; i++) {
            v_item = caml_copy_double((double)tmp[i]);
            Store_field(v_arr, (mlsize_t)i, v_item);
        }
    }
    free(tmp);
    CAMLreturn(v_arr);
}


// - Numeric & String Read Helpers                                         - //

/* Read a numeric HDF5 dataset into a temporary C-heap buffer [*out_buf].
 * Caveat: C-heap staging avoids calling OCaml Bigarray allocation while the
 * runtime lock is released or holding [atome_h5_mutex] while OCaml GC could
 * run. [max_ocaml_elems] enforces OCaml [Max_wosize] bounds before [malloc].
 */
static const char*
read_numeric_dataset_unlocked(struct atome_h5_handle* h,
                              const char*             path_dup,
                              hid_t                   mem_type,
                              size_t                  elem_size,
                              size_t                  max_ocaml_elems,
                              bool                    with_dims,
                              int32_t*                out_ndims,
                              hsize_t   out_hdims[ATOME_H5_MAX_DIMS],
                              hssize_t* out_npts,
                              void**    out_buf)
{
    int32_t     ndims                    = 0;
    hsize_t     hdims[ATOME_H5_MAX_DIMS] = {};
    hssize_t    npts                     = 0;
    void*       tmp                      = nullptr;
    const char* err_op                   = nullptr;

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();

    if (h->closed || h->fid < 0) {
        err_op = "HDF5 handle closed";
    } else {
        const hid_t dset = H5Dopen2(h->fid, path_dup, H5P_DEFAULT);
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
                        for (int32_t i = 0; !err_op && i < ndims; i++) {
                            if (hdims[i] > (hsize_t)Max_long) {
                                err_op = "H5Sget_simple_extent_dims (OCaml "
                                         "int overflow)";
                            }
                        }
                    }
                }
                if (!err_op) {
                    npts = H5Sget_simple_extent_npoints(space);
                    if (npts < 0 || (size_t)npts > max_ocaml_elems
                        || (size_t)npts > SIZE_MAX / elem_size) {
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
    char         stack_buf[256];
    char* buf = (len + 1U <= sizeof(stack_buf)) ? stack_buf : malloc(len + 1U);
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
            if (buf != stack_buf)
                free(buf);
            return (ex < 0) ? -1 : 0;
        }
        p += seg_len;
        if (slash)
            p++;
    }
    if (buf != stack_buf)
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
            if (sl > ATOME_MAX_CAML_STRING_LEN) {
                err_op = "vlen string exceeds OCaml max string length";
                break;
            }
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
    if (slen == 0U || slen > ATOME_MAX_CAML_STRING_LEN
        || (size_t)npts > SIZE_MAX / slen) {
        return "H5Tget_size invalid";
    }
    const H5T_str_t pad  = H5Tget_strpad(ftype);
    uint8_t*        rbuf = calloc((size_t)npts, slen);
    if (!rbuf)
        return "calloc (fixed str)";

    const char* err_op = nullptr;
    if (H5Dread(dset, ftype, H5S_ALL, H5S_ALL, H5P_DEFAULT, rbuf) < 0) {
        err_op = "H5Dread (fixed str)";
    } else {
        for (hssize_t i = 0; i < npts; i++) {
            const uint8_t* item   = rbuf + ((size_t)i * slen);
            const uint8_t* nul    = memchr(item, '\0', slen);
            size_t         actual = nul ? (size_t)(nul - item) : slen;
            if (pad == H5T_STR_SPACEPAD) {
                while (actual > 0U && item[actual - 1U] == (uint8_t)' ') {
                    actual--;
                }
            }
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
    if (npts < 0 || (size_t)npts > (size_t)Max_wosize
        || (size_t)npts > SIZE_MAX / sizeof(uint8_t*)) {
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

/* Open an HDF5 file read-only; returns lifecycle-tracked custom handle. */
CAMLprim value caml_atome_h5_open_readonly(value v_path)
{
    CAMLparam1(v_path);
    CAMLlocal1(v_box);
    char* path_dup = dup_caml_cstr(v_path, "H5Fopen");
    if (!path_dup)
        fail_with_path("malloc (H5Fopen)", String_val(v_path));

    struct atome_h5_handle* h = nullptr;
    v_box                     = alloc_h5_handle_box(&h);

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const hid_t fid = H5Fopen(path_dup, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (fid >= 0) {
        h->fid    = fid;
        h->closed = false;
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (fid < 0)
        fail_op_free("H5Fopen", path_dup);
    free(path_dup);
    CAMLreturn(v_box);
}

/* Return [true] iff every prefix component of [v_path] resolves in HDF5 file
 * [v_fid]. */
CAMLprim value caml_atome_h5_exists(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    struct atome_h5_handle* h        = require_h5_handle(v_fid, "H5Lexists");
    char*                   path_dup = dup_caml_cstr(v_path, "H5Lexists");
    if (!path_dup)
        fail_with_path("malloc (H5Lexists)", String_val(v_path));

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    int32_t rc = -1;
    if (!h->closed && h->fid >= 0) {
        rc = path_exists_rec(h->fid, path_dup);
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (rc < 0)
        fail_op_free("H5Lexists", path_dup);
    free(path_dup);
    CAMLreturn(Val_bool(rc > 0));
}


// - OCaml Read Primitives                                                 - //

/* Read float64 dataset as [(dims, float_array)] with OCaml int-array shape. */
CAMLprim value caml_atome_h5_read_f64_shaped(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal3(v_dims, v_arr, v_pair);
    struct atome_h5_handle* h = require_h5_handle(v_fid, "read_f64_shaped");
    char* path_dup            = dup_caml_cstr(v_path, "read_f64_shaped");
    if (!path_dup)
        fail_with_path("malloc (f64 read)", String_val(v_path));

    int32_t     ndims                    = 0;
    hsize_t     hdims[ATOME_H5_MAX_DIMS] = {};
    hssize_t    npts                     = 0;
    void*       raw                      = nullptr;
    const char* err_op                   = read_numeric_dataset_unlocked(
        h,
        path_dup,
        H5T_NATIVE_DOUBLE,
        sizeof(atome_f64),
        (size_t)(Max_wosize / Double_wosize),
        true,
        &ndims,
        hdims,
        &npts,
        &raw);
    if (err_op)
        fail_op_free(err_op, path_dup);
    free(path_dup);

    /* Free [raw] via [caml_f64_array_of_c_buf] before allocating [v_dims] and
     * [v_pair] so no C-heap buffer stays live across subsequent allocations.
     */
    v_arr  = caml_f64_array_of_c_buf(raw, npts);
    v_dims = (ndims == 0) ? Atom(0) : caml_alloc_tuple((mlsize_t)ndims);
    for (int32_t i = 0; i < ndims; i++) {
        Store_field(v_dims, (mlsize_t)i, Val_long((intnat)hdims[i]));
    }
    v_pair = caml_alloc_tuple(2);
    Store_field(v_pair, 0, v_dims);
    Store_field(v_pair, 1, v_arr);
    CAMLreturn(v_pair);
}

/* Read float64 dataset directly as a flat OCaml [float array], skipping shape
 * metadata queries. */
CAMLprim value caml_atome_h5_read_f64_flat(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    struct atome_h5_handle* h = require_h5_handle(v_fid, "read_f64_flat");
    char*                   path_dup = dup_caml_cstr(v_path, "read_f64_flat");
    if (!path_dup)
        fail_with_path("malloc (f64 flat read)", String_val(v_path));

    hssize_t    npts   = 0;
    void*       raw    = nullptr;
    const char* err_op = read_numeric_dataset_unlocked(
        h,
        path_dup,
        H5T_NATIVE_DOUBLE,
        sizeof(atome_f64),
        (size_t)(Max_wosize / Double_wosize),
        false,
        nullptr,
        nullptr,
        &npts,
        &raw);
    if (err_op)
        fail_op_free(err_op, path_dup);
    free(path_dup);

    CAMLreturn(caml_f64_array_of_c_buf(raw, npts));
}

/* Read integer dataset directly into a flat OCaml [int array], rejecting
 * values outside OCaml's signed 63-bit [int] range instead of truncating. */
CAMLprim value caml_atome_h5_read_int_flat(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal1(v_arr);
    struct atome_h5_handle* h = require_h5_handle(v_fid, "read_int_flat");
    char*                   path_dup = dup_caml_cstr(v_path, "read_int_flat");
    if (!path_dup)
        fail_with_path("malloc (int read)", String_val(v_path));

    hssize_t    npts   = 0;
    void*       raw    = nullptr;
    const char* err_op = read_numeric_dataset_unlocked(h,
                                                       path_dup,
                                                       H5T_NATIVE_INT64,
                                                       sizeof(int64_t),
                                                       (size_t)Max_wosize,
                                                       false,
                                                       nullptr,
                                                       nullptr,
                                                       &npts,
                                                       &raw);
    if (err_op)
        fail_op_free(err_op, path_dup);

    int64_t* tmp = raw;
    if (npts <= 0 || !tmp) {
        free(tmp);
        free(path_dup);
        CAMLreturn(Atom(0));
    }
    for (hssize_t i = 0; i < npts; i++) {
        if (tmp[i] < (int64_t)Min_long || tmp[i] > (int64_t)Max_long) {
            free(tmp);
            fail_op_free("H5Dread (int64 out of OCaml int range)", path_dup);
        }
    }
    free(path_dup);

    v_arr = caml_alloc((mlsize_t)npts, 0);
    for (hssize_t i = 0; i < npts; i++) {
        Store_field(v_arr, (mlsize_t)i, Val_long((intnat)tmp[i]));
    }
    free(tmp);
    CAMLreturn(v_arr);
}

/* Read int64 dataset directly into a flat OCaml [int64 array]. */
CAMLprim value caml_atome_h5_read_i64_flat(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal2(v_arr, v_item);
    struct atome_h5_handle* h = require_h5_handle(v_fid, "read_i64_flat");
    char*                   path_dup = dup_caml_cstr(v_path, "read_i64_flat");
    if (!path_dup)
        fail_with_path("malloc (i64 read)", String_val(v_path));

    hssize_t    npts   = 0;
    void*       raw    = nullptr;
    const char* err_op = read_numeric_dataset_unlocked(h,
                                                       path_dup,
                                                       H5T_NATIVE_INT64,
                                                       sizeof(int64_t),
                                                       (size_t)Max_wosize,
                                                       false,
                                                       nullptr,
                                                       nullptr,
                                                       &npts,
                                                       &raw);
    if (err_op)
        fail_op_free(err_op, path_dup);
    free(path_dup);

    int64_t* tmp = raw;
    if (npts <= 0 || !tmp) {
        free(tmp);
        CAMLreturn(Atom(0));
    }
    v_arr = caml_alloc((mlsize_t)npts, 0);
    for (hssize_t i = 0; i < npts; i++) {
        Store_field(v_arr, (mlsize_t)i, Val_unit);
    }
    for (hssize_t i = 0; i < npts; i++) {
        v_item = caml_copy_int64(tmp[i]);
        Store_field(v_arr, (mlsize_t)i, v_item);
    }
    free(tmp);
    CAMLreturn(v_arr);
}

/* Read 1D HDF5 string dataset (variable or fixed-width) into OCaml [string
 * array]. */
CAMLprim value caml_atome_h5_read_strings(value v_fid, value v_path)
{
    CAMLparam2(v_fid, v_path);
    CAMLlocal2(v_arr, v_str);
    struct atome_h5_handle* h      = require_h5_handle(v_fid, "read_strings");
    hssize_t                npts   = 0;
    uint8_t**               copies = nullptr;
    size_t*                 lens   = nullptr;
    const char*             err_op = nullptr;
    char*                   path_dup = dup_caml_cstr(v_path, "read_strings");
    if (!path_dup)
        fail_with_path("malloc (str read)", String_val(v_path));

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    if (h->closed || h->fid < 0) {
        err_op = "HDF5 handle closed";
    } else {
        const hid_t dset = H5Dopen2(h->fid, path_dup, H5P_DEFAULT);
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
    CAMLlocal1(v_box);
    char* path_dup = dup_caml_cstr(v_path, "H5Fcreate");
    if (!path_dup)
        fail_with_path("malloc (H5Fcreate)", String_val(v_path));

    struct atome_h5_handle* h = nullptr;
    v_box                     = alloc_h5_handle_box(&h);

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    const hid_t fcpl = untimed_create_plist(H5P_FILE_CREATE);
    hid_t       fid  = H5I_INVALID_HID;
    if (fcpl >= 0) {
        fid = H5Fcreate(path_dup, H5F_ACC_TRUNC, fcpl, H5P_DEFAULT);
        close_plist(fcpl);
        if (fid >= 0) {
            h->fid    = fid;
            h->closed = false;
        }
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (fid < 0)
        fail_op_free("H5Fcreate", path_dup);
    free(path_dup);
    CAMLreturn(v_box);
}

/* Close HDF5 file handle [v_fid]; rejects double-close safely. */
CAMLprim value caml_atome_h5_close(value v_fid)
{
    CAMLparam1(v_fid);
    struct atome_h5_handle* h = require_h5_handle(v_fid, "H5Fclose");

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    bool   already_closed = h->closed || h->fid < 0;
    herr_t rc             = 0;
    if (!already_closed) {
        rc        = H5Fclose(h->fid);
        h->fid    = H5I_INVALID_HID;
        h->closed = true;
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    if (already_closed)
        caml_failwith("H5Fclose: handle already closed");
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
    struct atome_h5_handle* h     = require_h5_handle(v_fid, "write_f64");
    int32_t                 ndims = 0;
    hsize_t                 hdims[ATOME_H5_MAX_DIMS] = {};
    size_t                  expected                 = 0U;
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
    } else if (expected != 0U) {
        fail_with_path("H5Dwrite (f64 array len)", String_val(v_path));
    }

    char* path_dup = dup_caml_cstr(v_path, "H5Dwrite (f64)");
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (f64 array path)", String_val(v_path));
    }
    const int32_t rc = write_dataset_unlocked(h,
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

/* Write an OCaml [int array] directly as [H5T_STD_U32LE] without Bigarray or
 * boxed int32 staging. */
CAMLprim value caml_atome_h5_write_u32_array(value v_fid,
                                             value v_path,
                                             value v_dims,
                                             value v_arr)
{
    CAMLparam4(v_fid, v_path, v_dims, v_arr);
    struct atome_h5_handle* h     = require_h5_handle(v_fid, "write_u32");
    int32_t                 ndims = 0;
    hsize_t                 hdims[ATOME_H5_MAX_DIMS] = {};
    size_t                  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0)
        fail_with_path("H5Dwrite (u32 dims)", String_val(v_path));
    const size_t len = (size_t)Wosize_val(v_arr);
    if (len != expected)
        fail_with_path("H5Dwrite (u32 len)", String_val(v_path));
    uint32_t* buf = nullptr;
    if (len > 0U) {
        buf = malloc(len * sizeof(*buf));
        if (!buf)
            fail_with_path("malloc (u32)", String_val(v_path));
        for (size_t i = 0U; i < len; i++) {
            const intnat v = Long_val(Field(v_arr, (mlsize_t)i));
            if (v < 0 || (uint64_t)v > (uint64_t)UINT32_MAX) {
                free(buf);
                caml_invalid_argument(
                    "Hdf5.write_u32 value out of uint32 range");
            }
            buf[i] = (uint32_t)v;
        }
    }
    char* path_dup = dup_caml_cstr(v_path, "H5Dwrite (u32)");
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (u32 path)", String_val(v_path));
    }
    const int32_t rc = write_dataset_unlocked(h,
                                              path_dup,
                                              H5T_STD_U32LE,
                                              H5T_NATIVE_UINT32,
                                              ndims,
                                              hdims,
                                              expected,
                                              buf,
                                              len);
    free(buf);
    if (rc < 0)
        fail_op_free("H5Dwrite (u32)", path_dup);
    free(path_dup);
    CAMLreturn(Val_unit);
}

/* Write an OCaml [int array] directly as [H5T_STD_I32LE]. */
CAMLprim value caml_atome_h5_write_i32_array(value v_fid,
                                             value v_path,
                                             value v_dims,
                                             value v_arr)
{
    CAMLparam4(v_fid, v_path, v_dims, v_arr);
    struct atome_h5_handle* h     = require_h5_handle(v_fid, "write_i32");
    int32_t                 ndims = 0;
    hsize_t                 hdims[ATOME_H5_MAX_DIMS] = {};
    size_t                  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0)
        fail_with_path("H5Dwrite (i32 dims)", String_val(v_path));
    const size_t len = (size_t)Wosize_val(v_arr);
    if (len != expected)
        fail_with_path("H5Dwrite (i32 len)", String_val(v_path));
    int32_t* buf = nullptr;
    if (len > 0U) {
        buf = malloc(len * sizeof(*buf));
        if (!buf)
            fail_with_path("malloc (i32)", String_val(v_path));
        for (size_t i = 0U; i < len; i++) {
            const intnat v = Long_val(Field(v_arr, (mlsize_t)i));
            if (v < INT32_MIN || v > INT32_MAX) {
                free(buf);
                caml_invalid_argument(
                    "Hdf5.write_i32 value out of int32 range");
            }
            buf[i] = (int32_t)v;
        }
    }
    char* path_dup = dup_caml_cstr(v_path, "H5Dwrite (i32)");
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (i32 path)", String_val(v_path));
    }
    const int32_t rc = write_dataset_unlocked(h,
                                              path_dup,
                                              H5T_STD_I32LE,
                                              H5T_NATIVE_INT32,
                                              ndims,
                                              hdims,
                                              expected,
                                              buf,
                                              len);
    free(buf);
    if (rc < 0)
        fail_op_free("H5Dwrite (i32)", path_dup);
    free(path_dup);
    CAMLreturn(Val_unit);
}

/* Write an OCaml [int array] directly as [H5T_STD_U8LE]. */
CAMLprim value caml_atome_h5_write_u8_array(value v_fid,
                                            value v_path,
                                            value v_dims,
                                            value v_arr)
{
    CAMLparam4(v_fid, v_path, v_dims, v_arr);
    struct atome_h5_handle* h     = require_h5_handle(v_fid, "write_u8");
    int32_t                 ndims = 0;
    hsize_t                 hdims[ATOME_H5_MAX_DIMS] = {};
    size_t                  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0)
        fail_with_path("H5Dwrite (u8 dims)", String_val(v_path));
    const size_t len = (size_t)Wosize_val(v_arr);
    if (len != expected)
        fail_with_path("H5Dwrite (u8 len)", String_val(v_path));
    uint8_t* buf = nullptr;
    if (len > 0U) {
        buf = malloc(len * sizeof(*buf));
        if (!buf)
            fail_with_path("malloc (u8)", String_val(v_path));
        for (size_t i = 0U; i < len; i++) {
            const intnat v = Long_val(Field(v_arr, (mlsize_t)i));
            if (v < 0 || v > 255) {
                free(buf);
                caml_invalid_argument(
                    "Hdf5.write_u8 value out of uint8 range");
            }
            buf[i] = (uint8_t)v;
        }
    }
    char* path_dup = dup_caml_cstr(v_path, "H5Dwrite (u8)");
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (u8 path)", String_val(v_path));
    }
    const int32_t rc = write_dataset_unlocked(h,
                                              path_dup,
                                              H5T_STD_U8LE,
                                              H5T_NATIVE_UINT8,
                                              ndims,
                                              hdims,
                                              expected,
                                              buf,
                                              len);
    free(buf);
    if (rc < 0)
        fail_op_free("H5Dwrite (u8)", path_dup);
    free(path_dup);
    CAMLreturn(Val_unit);
}

/* Write OCaml [string array] as fixed-width NUL-padded [H5T_C_S1] strings
 * (max_len >= 1 since HDF5 rejects zero-byte string datatypes). Rejects
 * embedded NUL bytes to avoid silent truncation on read-back. */
CAMLprim value caml_atome_h5_write_strings(value v_fid,
                                           value v_path,
                                           value v_dims,
                                           value v_strs)
{
    CAMLparam4(v_fid, v_path, v_dims, v_strs);
    struct atome_h5_handle* h     = require_h5_handle(v_fid, "write_strings");
    int32_t                 ndims = 0;
    hsize_t                 hdims[ATOME_H5_MAX_DIMS] = {};
    size_t                  expected                 = 0U;
    if (extract_dims(v_dims, &ndims, hdims, &expected) < 0) {
        fail_with_path("H5Dwrite (str dims)", String_val(v_path));
    }
    const mlsize_t n = Wosize_val(v_strs);
    if ((size_t)n != expected) {
        fail_with_path("H5Dwrite (str len)", String_val(v_path));
    }
    size_t max_len = 1U;
    for (mlsize_t i = 0U; i < n; i++) {
        const value  v_s = Field(v_strs, i);
        const size_t sl  = (size_t)caml_string_length(v_s);
        if (sl > 0U && memchr(Bytes_val(v_s), '\0', sl) != nullptr) {
            caml_invalid_argument(
                "Hdf5.write_strings: string element contains embedded NUL");
        }
        const size_t l = sl + 1U;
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
    char* path_dup = dup_caml_cstr(v_path, "H5Dwrite (str)");
    if (!path_dup) {
        free(buf);
        fail_with_path("malloc (write_strings)", String_val(v_path));
    }

    caml_release_runtime_system();
    pthread_mutex_lock(&atome_h5_mutex);
    silence_h5_errors_locked();
    int32_t rc = -1;
    if (!h->closed && h->fid >= 0) {
        const hid_t str_type = H5Tcopy(H5T_C_S1);
        if (str_type >= 0) {
            if (H5Tset_size(str_type, max_len) >= 0
                && H5Tset_strpad(str_type, H5T_STR_NULLTERM) >= 0) {
                rc = write_dataset_c(h->fid,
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
    }
    pthread_mutex_unlock(&atome_h5_mutex);
    caml_acquire_runtime_system();

    free(buf);
    if (rc < 0)
        fail_op_free("H5Dwrite (str)", path_dup);
    free(path_dup);
    CAMLreturn(Val_unit);
}
