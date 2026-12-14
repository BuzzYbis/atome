#define H5_USE_200_API 1
#include <hdf5.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>

int64_t atome_h5_open_readonly(const char *path) {
    if (!path) return -1;
    /* Suppress libhdf5 stderr stack traces on expected error/probe paths. */
    H5Eset_auto2(H5E_DEFAULT, NULL, NULL);
    hid_t fid = H5Fopen(path, H5F_ACC_RDONLY, H5P_DEFAULT);
    return (fid < 0) ? -1 : (int64_t)fid;
}

int atome_h5_file_stat(int64_t fid, uint64_t *dev_out, uint64_t *ino_out, uint64_t *size_out) {
    if (fid < 0 || !dev_out || !ino_out || !size_out) return -1;
    hid_t fapl = H5Fget_access_plist((hid_t)fid);
    if (fapl < 0) return -1;
    hid_t drv = H5Pget_driver(fapl);
    H5Pclose(fapl);
    if (drv != H5FD_SEC2) return -1;

    void *os_handle = NULL;
    if (H5Fget_vfd_handle((hid_t)fid, H5P_DEFAULT, &os_handle) < 0 || !os_handle) {
        return -1;
    }
    int fd = *(int *)os_handle;
#ifdef _WIN32
    struct _stat64 st;
    if (_fstat64(fd, &st) != 0) {
        return -1;
    }
#else
    struct stat st;
    if (fstat(fd, &st) != 0) {
        return -1;
    }
#endif
    *dev_out = (uint64_t)st.st_dev;
    *ino_out = (uint64_t)st.st_ino;
    *size_out = (uint64_t)st.st_size;
    return 0;
}

int atome_h5_close(int64_t fid) {
    if (fid < 0) return -1;
    return (H5Fclose((hid_t)fid) < 0) ? -1 : 0;
}

int atome_h5_path_exists(int64_t fid, const char *path) {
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
        htri_t ex = H5Lexists((hid_t)fid, buf, H5P_DEFAULT);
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

int atome_h5_dataset_info(
    int64_t fid,
    const char *path,
    int *ndims_out,
    uint64_t *dims_out,
    int max_dims,
    uint64_t *total_len_out
) {
    if (fid < 0 || !path || !ndims_out || !total_len_out || max_dims < 0 || (max_dims > 0 && !dims_out)) {
        return -1;
    }
    hid_t dset = H5Dopen2((hid_t)fid, path, H5P_DEFAULT);
    if (dset < 0) return -1;
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
        H5Dclose(dset);
        return -1;
    }
    int ndims = H5Sget_simple_extent_ndims(space);
    if (ndims < 0 || ndims > max_dims) {
        H5Sclose(space);
        H5Dclose(dset);
        return -1;
    }
    *ndims_out = ndims;
    if (ndims == 0) {
        *total_len_out = 1;
    } else {
        hsize_t hdims[16];
        if (ndims > 16 || H5Sget_simple_extent_dims(space, hdims, NULL) < 0) {
            H5Sclose(space);
            H5Dclose(dset);
            return -1;
        }
        uint64_t total = 1;
        for (int i = 0; i < ndims; i++) {
            uint64_t d = (uint64_t)hdims[i];
            dims_out[i] = d;
            if (d == 0) {
                total = 0;
            } else if (total > UINT64_MAX / d) {
                H5Sclose(space);
                H5Dclose(dset);
                return -1;
            } else {
                total *= d;
            }
        }
        *total_len_out = total;
    }
    H5Sclose(space);
    H5Dclose(dset);
    return 0;
}

static int read_dataset_typed(
    int64_t fid,
    const char *path,
    hid_t mem_type,
    void *buf,
    uint64_t expected_len
) {
    if (fid < 0 || !path || (expected_len > 0 && !buf)) return -1;
    hid_t dset = H5Dopen2((hid_t)fid, path, H5P_DEFAULT);
    if (dset < 0) return -1;
    hid_t dtype = H5Dget_type(dset);
    if (dtype < 0) {
        H5Dclose(dset);
        return -1;
    }
    H5T_class_t dcls = H5Tget_class(dtype);
    H5T_class_t mcls = H5Tget_class(mem_type);
    size_t dsz = H5Tget_size(dtype);
    size_t msz = H5Tget_size(mem_type);
    int type_ok = (dcls != H5T_NO_CLASS && dcls == mcls && dsz > 0 && dsz == msz);
    if (type_ok && mcls == H5T_INTEGER) {
        H5T_sign_t dsgn = H5Tget_sign(dtype);
        H5T_sign_t msgn = H5Tget_sign(mem_type);
        if (dsgn == H5T_SGN_ERROR || dsgn != msgn) {
            type_ok = 0;
        }
    }
    H5Tclose(dtype);
    if (!type_ok) {
        H5Dclose(dset);
        return -1;
    }
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
        H5Dclose(dset);
        return -1;
    }
    hssize_t npts = H5Sget_simple_extent_npoints(space);
    if (npts < 0 || (uint64_t)npts != expected_len) {
        H5Sclose(space);
        H5Dclose(dset);
        return -1;
    }
    herr_t st = 0;
    if (expected_len > 0) {
        st = H5Dread(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf);
    }
    H5Sclose(space);
    H5Dclose(dset);
    return (st < 0) ? -1 : 0;
}

int atome_h5_read_f64(int64_t fid, const char *path, double *buf, uint64_t expected_len) {
    return read_dataset_typed(fid, path, H5T_NATIVE_DOUBLE, buf, expected_len);
}

int atome_h5_read_u32(int64_t fid, const char *path, uint32_t *buf, uint64_t expected_len) {
    return read_dataset_typed(fid, path, H5T_NATIVE_UINT32, buf, expected_len);
}

int atome_h5_read_u8(int64_t fid, const char *path, uint8_t *buf, uint64_t expected_len) {
    return read_dataset_typed(fid, path, H5T_NATIVE_UINT8, buf, expected_len);
}

int atome_h5_read_i32(int64_t fid, const char *path, int32_t *buf, uint64_t expected_len) {
    return read_dataset_typed(fid, path, H5T_NATIVE_INT32, buf, expected_len);
}

int atome_h5_read_i64(int64_t fid, const char *path, int64_t *buf, uint64_t expected_len) {
    return read_dataset_typed(fid, path, H5T_NATIVE_INT64, buf, expected_len);
}

static int write_dataset_simple(
    hid_t parent,
    const char *name,
    hid_t dtype,
    int ndims,
    const hsize_t *dims,
    const void *data
) {
    hid_t space = (ndims == 0)
        ? H5Screate(H5S_SCALAR)
        : H5Screate_simple(ndims, dims, NULL);
    if (space < 0) return -1;
    hid_t dset = H5Dcreate2(parent, name, dtype, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) {
        H5Sclose(space);
        return -1;
    }
    herr_t st = H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(dset);
    H5Sclose(space);
    return (st < 0) ? -1 : 0;
}

int atome_h5_create_mock_openmc_sp(
    const char *path,
    double k_mean,
    double k_std,
    int32_t n_realizations,
    uint32_t tally_id,
    const double *results,
    uint64_t n_bins,
    uint64_t n_scores
) {
    if (!path) return -1;
    hid_t fid = H5Fcreate(path, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (fid < 0) return -1;

    double k_pair[2] = { k_mean, k_std };
    hsize_t k_dims[1] = { 2 };
    if (write_dataset_simple(fid, "k_combined", H5T_NATIVE_DOUBLE, 1, k_dims, k_pair) < 0) {
        H5Fclose(fid);
        return -1;
    }
    if (n_bins > 0 && n_scores > 0 && results) {
        hid_t g_tallies = H5Gcreate2(fid, "/tallies", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g_tallies < 0) {
            H5Fclose(fid);
            return -1;
        }
        char tally_name[64];
        snprintf(tally_name, sizeof(tally_name), "tally %u", tally_id);
        hid_t g_t = H5Gcreate2(g_tallies, tally_name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g_t < 0) {
            H5Gclose(g_tallies);
            H5Fclose(fid);
            return -1;
        }
        int rc1 = write_dataset_simple(g_t, "n_realizations", H5T_NATIVE_INT32, 0, NULL, &n_realizations);
        hsize_t r_dims[3] = { (hsize_t)n_bins, (hsize_t)n_scores, 2 };
        int rc2 = write_dataset_simple(g_t, "results", H5T_NATIVE_DOUBLE, 3, r_dims, results);
        H5Gclose(g_t);
        H5Gclose(g_tallies);
        if (rc1 < 0 || rc2 < 0) {
            H5Fclose(fid);
            return -1;
        }
    }
    return (H5Fclose(fid) < 0) ? -1 : 0;
}
