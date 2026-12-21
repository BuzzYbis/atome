// SPDX-License-Identifier: MIT

//! Safe RAII wrapper over the sole C `libhdf5` FFI shim (`c/hdf5_shim.c`).
//!
//! All calls into `libhdf5` are serialized by [`HDF5_LOCK`] because native builds
//! are not guaranteed thread-safe. [`Hdf5File`] owns a single file handle, opts
//! out of `Send`/`Sync`, enforces [`MAX_DATASET_ELEMS`] before allocation, and
//! closes the handle exactly once in `Drop`.

#![allow(
    unsafe_code,
    reason = "Sole C libhdf5 FFI boundary isolated strictly to atome-io"
)]

use std::ffi::CString;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Mutex;

use crate::IoError;
use atome_kernel::cast::{u64_to_usize, usize_to_u64};
#[cfg(all(test, feature = "test-helpers"))]
use atome_kernel::hdf5_schema::validate_hdf5_openmc_tally_len;
use atome_kernel::hdf5_schema::{
    HDF5_MAX_DATASET_ELEMS, HDF5_MAX_RANK, checked_hdf5_shape_len,
    validate_hdf5_buffer_len,
};

// - constants section                                                                - //

/// Safe upper bound on elements read from a single HDF5 dataset (512 MiB for `f64`).
pub const MAX_DATASET_ELEMS: usize = HDF5_MAX_DATASET_ELEMS;

// - statics section                                                                  - //

/// Global mutex serializing all calls into `libhdf5` (not guaranteed thread-safe).
static HDF5_LOCK: Mutex<()> = Mutex::new(());

// - structures section                                                               - //

/// Owned read-only HDF5 file handle closed automatically on `Drop` (`!Send`, `!Sync`).
pub(crate) struct Hdf5File {
    fid: i64,
    /// Opt out of `Send` and `Sync` because `libhdf5` handles are not thread-safe.
    _not_send_sync: PhantomData<*const ()>,
}

impl Hdf5File {
    // constructors
    /// Opens an existing HDF5 file read-only via `libhdf5`.
    pub(crate) fn open_readonly(path: &Path) -> Result<Self, IoError> {
        let s = path
            .to_str()
            .ok_or_else(|| IoError::InvalidInput("non-UTF8 HDF5 path".to_string()))?;
        let cstr = CString::new(s).map_err(|_| {
            IoError::InvalidInput("interior NUL in HDF5 path".to_string())
        })?;
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `cstr.as_ptr()` is a valid NUL-terminated UTF-8 path;
        // `HDF5_LOCK` is held.
        let fid = unsafe { atome_h5_open_readonly(cstr.as_ptr()) };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if fid < 0 {
            return Err(IoError::Hdf5(format!(
                "failed to open HDF5 file '{}'",
                path.display()
            )));
        }
        Ok(Self {
            fid,
            _not_send_sync: PhantomData,
        })
    }

    // functions
    /// Returns `(st_dev, st_ino, st_size)` via `fstat` on the open HDF5 file descriptor.
    pub(crate) fn fstat_identity(&self) -> Result<(u64, u64, u64), IoError> {
        let mut dev: u64 = 0;
        let mut ino: u64 = 0;
        let mut size: u64 = 0;
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `self.fid` is an open HDF5 handle owned by `self`, raw out
        // pointers point to initialized locals, and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_file_stat(self.fid, &raw mut dev, &raw mut ino, &raw mut size)
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Integrity(
                "failed to fstat open HDF5 file descriptor".to_string(),
            ));
        }
        Ok((dev, ino, size))
    }

    /// Returns whether `h5_path` exists in the file (group or dataset).
    pub(crate) fn exists(&self, h5_path: &str) -> Result<bool, IoError> {
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `self.fid` is valid and `cstr` is a valid NUL-terminated
        // dataset path; `HDF5_LOCK` is held.
        let rc = unsafe { atome_h5_path_exists(self.fid, cstr.as_ptr()) };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc < 0 {
            return Err(IoError::Hdf5(format!(
                "HDF5 path check failed for '{h5_path}'"
            )));
        }
        Ok(rc > 0)
    }

    /// Queries dataset rank/shape and total element count, enforcing `rank <= HDF5_MAX_RANK`
    /// and [`MAX_DATASET_ELEMS`] via `C38` (`validate_hdf5_buffer_len`) before allocation.
    fn dataset_info(&self, h5_path: &str) -> Result<(Vec<usize>, usize), IoError> {
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut ndims: std::ffi::c_int = 0;
        let mut dims = [0_u64; HDF5_MAX_RANK];
        let max_dims = std::ffi::c_int::try_from(HDF5_MAX_RANK).map_err(|_| {
            IoError::InvalidInput("HDF5_MAX_RANK overflows c_int".to_string())
        })?;
        let mut total_len: u64 = 0;
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `dims` has capacity `HDF5_MAX_RANK` matching `max_dims`, all
        // out-pointers are valid, and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_dataset_info(
                self.fid,
                cstr.as_ptr(),
                &raw mut ndims,
                dims.as_mut_ptr(),
                max_dims,
                &raw mut total_len,
            )
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to inspect HDF5 dataset '{h5_path}'"
            )));
        }
        let ndims_usize = usize::try_from(ndims).map_err(|_| {
            IoError::Hdf5(format!("HDF5 dataset '{h5_path}' negative ndims ({ndims})"))
        })?;
        if ndims_usize > dims.len() {
            return Err(IoError::Hdf5(format!(
                "HDF5 dataset '{h5_path}' rank {ndims_usize} exceeds {HDF5_MAX_RANK}"
            )));
        }
        let mut shape = Vec::with_capacity(ndims_usize);
        for &d in &dims[..ndims_usize] {
            shape.push(u64_to_usize(d)?);
        }
        let total_usize = u64_to_usize(total_len)?;
        if !validate_hdf5_buffer_len(&shape, total_usize, MAX_DATASET_ELEMS) {
            return Err(IoError::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' shape {shape:?} / element count {total_usize} violates C38 bounds (max {MAX_DATASET_ELEMS})"
            )));
        }
        Ok((shape, total_usize))
    }

    /// Reads an HDF5 dataset of any shape into a flat row-major `Vec<f64>`.
    pub(crate) fn read_f64_vec(
        &self,
        h5_path: &str,
    ) -> Result<(Vec<usize>, Vec<f64>), IoError> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0.0_f64; len];
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `buf` is allocated with exactly `len` elements matching
        // `expected_len` and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_read_f64(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), expected_len)
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read f64 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    /// Reads an `f64` dataset in a single `H5Dopen2` pass, validating `expected_shape`
    /// and [`MAX_DATASET_ELEMS`] before allocation.
    pub(crate) fn read_f64_shaped(
        &self,
        h5_path: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f64>, IoError> {
        let (ndims, dims_u64, len) = checked_expected_shape(h5_path, expected_shape)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0.0_f64; len];
        let dims_ptr = if ndims == 0 {
            std::ptr::null()
        } else {
            dims_u64.as_ptr()
        };
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `dims_ptr` points to `ndims` valid `u64` entries (or null when 0),
        // `buf` has capacity/len `len == expected_len`, and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_read_f64_shaped(
                self.fid,
                cstr.as_ptr(),
                ndims,
                dims_ptr,
                buf.as_mut_ptr(),
                expected_len,
            )
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read f64 dataset '{h5_path}' with expected shape {expected_shape:?}"
            )));
        }
        Ok(buf)
    }

    /// Reads a scalar `f64` dataset (shape `[]` or `[1]`) in a single `H5Dopen2` pass.
    pub(crate) fn read_f64_scalar(&self, h5_path: &str) -> Result<f64, IoError> {
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut val = 0.0_f64;
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `val` is a valid stack `f64` out-pointer and `HDF5_LOCK` is held.
        let rc =
            unsafe { atome_h5_read_f64_scalar(self.fid, cstr.as_ptr(), &raw mut val) };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read scalar f64 ([] or [1]) at '{h5_path}'"
            )));
        }
        Ok(val)
    }

    /// Reads an HDF5 dataset of any shape into a flat row-major `Vec<u32>`.
    pub(crate) fn read_u32_vec(
        &self,
        h5_path: &str,
    ) -> Result<(Vec<usize>, Vec<u32>), IoError> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u32; len];
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `buf` is allocated with exactly `len` elements matching
        // `expected_len` and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_read_u32(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), expected_len)
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read u32 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    /// Reads a `u32` dataset in a single `H5Dopen2` pass, validating `expected_shape`
    /// and [`MAX_DATASET_ELEMS`] before allocation.
    pub(crate) fn read_u32_shaped(
        &self,
        h5_path: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<u32>, IoError> {
        let (ndims, dims_u64, len) = checked_expected_shape(h5_path, expected_shape)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u32; len];
        let dims_ptr = if ndims == 0 {
            std::ptr::null()
        } else {
            dims_u64.as_ptr()
        };
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `dims_ptr` points to `ndims` valid `u64` entries (or null when 0),
        // `buf` has capacity/len `len == expected_len`, and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_read_u32_shaped(
                self.fid,
                cstr.as_ptr(),
                ndims,
                dims_ptr,
                buf.as_mut_ptr(),
                expected_len,
            )
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read u32 dataset '{h5_path}' with expected shape {expected_shape:?}"
            )));
        }
        Ok(buf)
    }

    /// Reads a scalar `u32` dataset (shape `[]` or `[1]`) in a single `H5Dopen2` pass.
    pub(crate) fn read_u32_scalar(&self, h5_path: &str) -> Result<u32, IoError> {
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut val = 0_u32;
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `val` is a valid stack `u32` out-pointer and `HDF5_LOCK` is held.
        let rc =
            unsafe { atome_h5_read_u32_scalar(self.fid, cstr.as_ptr(), &raw mut val) };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read scalar u32 ([] or [1]) at '{h5_path}'"
            )));
        }
        Ok(val)
    }

    /// Reads an HDF5 dataset of any shape into a flat row-major `Vec<u8>`.
    pub(crate) fn read_u8_vec(
        &self,
        h5_path: &str,
    ) -> Result<(Vec<usize>, Vec<u8>), IoError> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u8; len];
        let _guard = lock_hdf5();
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `buf` is allocated with exactly `len` elements matching
        // `expected_len` and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_read_u8(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), expected_len)
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if rc != 0 {
            return Err(IoError::Hdf5(format!(
                "failed to read u8 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    /// Reads a signed integer scalar (`[]` or `[1]`), trying `i64` first and
    /// widening `i32` for `OpenMC` statepoint compatibility.
    pub(crate) fn read_i64_scalar(&self, h5_path: &str) -> Result<i64, IoError> {
        let cstr = CString::new(h5_path)
            .map_err(|_| IoError::InvalidInput("invalid HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
        let mut val64: i64 = 0;
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `val64` points to a valid initialized `i64` and `HDF5_LOCK` is held.
        if unsafe { atome_h5_read_i64_scalar(self.fid, cstr.as_ptr(), &raw mut val64) }
            == 0
        {
            return Ok(val64);
        }
        // ---------------------------------- UNSAFE ---------------------------------- //
        let mut val32: i32 = 0;
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `val32` points to a valid initialized `i32` and `HDF5_LOCK` is held.
        if unsafe { atome_h5_read_i32_scalar(self.fid, cstr.as_ptr(), &raw mut val32) }
            == 0
        {
            return Ok(i64::from(val32));
        }
        // ---------------------------------- UNSAFE ---------------------------------- //
        Err(IoError::Hdf5(format!(
            "failed to read signed integer scalar dataset '{h5_path}'"
        )))
    }
}

impl Drop for Hdf5File {
    // required functions
    fn drop(&mut self) {
        if self.fid >= 0 {
            let _guard = lock_hdf5();
            // -------------------------------- UNSAFE -------------------------------- //
            // SAFETY: `self.fid` is a valid non-negative HDF5 handle owned
            // exclusively by `self` and closed once on drop.
            unsafe {
                let _ = atome_h5_close(self.fid);
            }
            // -------------------------------- UNSAFE -------------------------------- //
        }
    }
}

/// Test fixture specification for writing a minimal mock `OpenMC` statepoint HDF5 file.
#[cfg(all(test, feature = "test-helpers"))]
#[derive(Clone, Copy)]
pub(crate) struct MockOpenMcSp<'a> {
    pub(crate) k_mean: f64,
    pub(crate) k_std: f64,
    pub(crate) n_realizations: i32,
    pub(crate) tally_id: u32,
    pub(crate) results: &'a [f64],
    pub(crate) n_bins: u64,
    pub(crate) n_scores: u64,
}

// - functions section                                                                - //

/// Validates `expected_shape` rank (`<= HDF5_MAX_RANK`), checked element-count product,
/// and [`MAX_DATASET_ELEMS`] cap via `C38` (`checked_hdf5_shape_len`) before allocation.
fn checked_expected_shape(
    h5_path: &str,
    expected_shape: &[usize],
) -> Result<(std::ffi::c_int, [u64; HDF5_MAX_RANK], usize), IoError> {
    let total = checked_hdf5_shape_len(expected_shape, MAX_DATASET_ELEMS).ok_or_else(
        || {
            IoError::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' expected shape {expected_shape:?} violates C38 bounds (rank <= {HDF5_MAX_RANK}, elems <= {MAX_DATASET_ELEMS})"
            ))
        },
    )?;
    let ndims = std::ffi::c_int::try_from(expected_shape.len()).map_err(|_| {
        IoError::InvalidInput(format!("HDF5 dataset '{h5_path}' rank overflow"))
    })?;
    let mut dims_u64 = [0_u64; HDF5_MAX_RANK];
    for (slot, &d) in dims_u64.iter_mut().zip(expected_shape.iter()) {
        *slot = usize_to_u64(d)?;
    }
    Ok((ndims, dims_u64, total))
}

/// Acquires [`HDF5_LOCK`], recovering from poisoning so `Drop` still closes handles safely.
fn lock_hdf5() -> std::sync::MutexGuard<'static, ()> {
    HDF5_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// -------------------------------------- UNSAFE -------------------------------------- //
// SAFETY: C symbols are compiled statically from `c/hdf5_shim.c` via `build.rs`
// and linked with native `libhdf5`. All calls are serialized by `HDF5_LOCK` and
// pass valid C strings / buffers.
unsafe extern "C" {
    fn atome_h5_open_readonly(path: *const std::ffi::c_char) -> i64;
    fn atome_h5_close(fid: i64) -> std::ffi::c_int;
    fn atome_h5_file_stat(
        fid: i64,
        dev_out: *mut u64,
        ino_out: *mut u64,
        size_out: *mut u64,
    ) -> std::ffi::c_int;
    fn atome_h5_path_exists(fid: i64, path: *const std::ffi::c_char) -> std::ffi::c_int;
    fn atome_h5_dataset_info(
        fid: i64,
        path: *const std::ffi::c_char,
        ndims_out: *mut std::ffi::c_int,
        dims_out: *mut u64,
        max_dims: std::ffi::c_int,
        total_len_out: *mut u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_f64(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut f64,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_f64_shaped(
        fid: i64,
        path: *const std::ffi::c_char,
        expected_ndims: std::ffi::c_int,
        expected_dims: *const u64,
        buf: *mut f64,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_f64_scalar(
        fid: i64,
        path: *const std::ffi::c_char,
        out: *mut f64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_u32(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut u32,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_u32_shaped(
        fid: i64,
        path: *const std::ffi::c_char,
        expected_ndims: std::ffi::c_int,
        expected_dims: *const u64,
        buf: *mut u32,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_u32_scalar(
        fid: i64,
        path: *const std::ffi::c_char,
        out: *mut u32,
    ) -> std::ffi::c_int;
    fn atome_h5_read_u8(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut u8,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_i32_scalar(
        fid: i64,
        path: *const std::ffi::c_char,
        out: *mut i32,
    ) -> std::ffi::c_int;
    fn atome_h5_read_i64_scalar(
        fid: i64,
        path: *const std::ffi::c_char,
        out: *mut i64,
    ) -> std::ffi::c_int;
    #[cfg(all(test, feature = "test-helpers"))]
    pub(crate) fn atome_h5_create_mock_openmc_sp(
        path: *const std::ffi::c_char,
        k_mean: f64,
        k_std: f64,
        n_realizations: i32,
        tally_id: u32,
        results: *const f64,
        n_bins: u64,
        n_scores: u64,
    ) -> std::ffi::c_int;
}
// -------------------------------------- UNSAFE -------------------------------------- //

/// Creates a synthetic `OpenMC` HDF5 statepoint file for unit tests.
#[cfg(all(test, feature = "test-helpers"))]
pub(crate) fn create_mock_openmc_sp(
    path: &Path,
    spec: MockOpenMcSp<'_>,
) -> Result<(), IoError> {
    let n_bins = u64_to_usize(spec.n_bins)?;
    let n_scores = u64_to_usize(spec.n_scores)?;
    if !validate_hdf5_openmc_tally_len(n_bins, n_scores, spec.results.len()) {
        return Err(IoError::InvalidInput(format!(
            "mock OpenMC results len {} violates C38 [n_bins={}, n_scores={}, 2] bound",
            spec.results.len(),
            spec.n_bins,
            spec.n_scores,
        )));
    }
    let s = path
        .to_str()
        .ok_or_else(|| IoError::InvalidInput("non-UTF8 test HDF5 path".to_string()))?;
    let cstr = CString::new(s).map_err(|_| {
        IoError::InvalidInput("interior NUL in test HDF5 path".to_string())
    })?;
    let _guard = lock_hdf5();
    let ptr = if spec.results.is_empty() {
        std::ptr::null()
    } else {
        spec.results.as_ptr()
    };
    // ------------------------------------ UNSAFE ------------------------------------ //
    // SAFETY: `cstr` is NUL-terminated, `spec.results.len() == expected_len`
    // (`n_bins * n_scores * 2`) was verified above so `ptr` is valid for reads
    // of `expected_len` doubles (or null when zero), and `HDF5_LOCK` is held.
    let rc = unsafe {
        atome_h5_create_mock_openmc_sp(
            cstr.as_ptr(),
            spec.k_mean,
            spec.k_std,
            spec.n_realizations,
            spec.tally_id,
            ptr,
            spec.n_bins,
            spec.n_scores,
        )
    };
    // ------------------------------------ UNSAFE ------------------------------------ //
    if rc != 0 {
        return Err(IoError::Hdf5(
            "failed to create mock OpenMC statepoint".to_string(),
        ));
    }
    Ok(())
}
