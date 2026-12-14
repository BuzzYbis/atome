#![allow(
    unsafe_code,
    reason = "Sole C libhdf5 FFI boundary isolated strictly to atome-io"
)]

use std::ffi::CString;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Mutex;

use atome_data::SolverErr;
use atome_kernel::cast::{u64_to_usize, usize_to_u64};

/// Safe upper bound on elements read from a single HDF5 dataset (512 MiB for `f64`).
pub const MAX_DATASET_ELEMS: usize = 64 * 1024 * 1024;

/// Global mutex serializing all calls into `libhdf5` (not guaranteed thread-safe).
static HDF5_LOCK: Mutex<()> = Mutex::new(());

fn lock_hdf5() -> std::sync::MutexGuard<'static, ()> {
    HDF5_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// SAFETY: C symbols are compiled statically from `c/hdf5_shim.c` via `build.rs` and linked with
// native `libhdf5`. All calls are serialized by `HDF5_LOCK` and pass valid C strings / buffers.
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
    fn atome_h5_read_u32(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut u32,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_u8(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut u8,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_i32(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut i32,
        expected_len: u64,
    ) -> std::ffi::c_int;
    fn atome_h5_read_i64(
        fid: i64,
        path: *const std::ffi::c_char,
        buf: *mut i64,
        expected_len: u64,
    ) -> std::ffi::c_int;
    #[cfg(test)]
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

pub(crate) struct Hdf5File {
    fid: i64,
    /// Opt out of `Send` and `Sync` because `libhdf5` handles are not thread-safe.
    _not_send_sync: PhantomData<*const ()>,
}

impl Hdf5File {
    pub(crate) fn open_readonly(path: &Path) -> Result<Self, SolverErr> {
        let s = path
            .to_str()
            .ok_or_else(|| SolverErr::InvalidInput("non-UTF8 HDF5 path".to_string()))?;
        let cstr = CString::new(s)
            .map_err(|_| SolverErr::InvalidInput("interior NUL in HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
        // SAFETY: `cstr.as_ptr()` is a valid NUL-terminated UTF-8 path; `HDF5_LOCK` is held.
        let fid = unsafe { atome_h5_open_readonly(cstr.as_ptr()) };
        if fid < 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to open HDF5 file '{}'",
                path.display()
            )));
        }
        Ok(Self {
            fid,
            _not_send_sync: PhantomData,
        })
    }

    /// Returns `(st_dev, st_ino, st_size)` via `fstat` on the open HDF5 file descriptor.
    pub(crate) fn fstat_identity(&self) -> Result<(u64, u64, u64), SolverErr> {
        let mut dev: u64 = 0;
        let mut ino: u64 = 0;
        let mut size: u64 = 0;
        let _guard = lock_hdf5();
        // SAFETY: `self.fid` is an open HDF5 handle owned by `self`, raw out pointers point to initialized locals, and `HDF5_LOCK` is held.
        let rc = unsafe { atome_h5_file_stat(self.fid, &raw mut dev, &raw mut ino, &raw mut size) };
        if rc != 0 {
            return Err(SolverErr::IntegrityError(
                "failed to fstat open HDF5 file descriptor".to_string(),
            ));
        }
        Ok((dev, ino, size))
    }

    pub(crate) fn exists(&self, h5_path: &str) -> Result<bool, SolverErr> {
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
        // SAFETY: `self.fid` is valid and `cstr` is a valid NUL-terminated dataset path; `HDF5_LOCK` is held.
        let rc = unsafe { atome_h5_path_exists(self.fid, cstr.as_ptr()) };
        if rc < 0 {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 path check failed for '{h5_path}'"
            )));
        }
        Ok(rc > 0)
    }

    fn dataset_info(&self, h5_path: &str) -> Result<(Vec<usize>, usize), SolverErr> {
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut ndims: std::ffi::c_int = 0;
        let mut dims = [0_u64; 16];
        let mut total_len: u64 = 0;
        let _guard = lock_hdf5();
        // SAFETY: `dims` has capacity 16 matching `max_dims = 16`, all out-pointers are valid, and `HDF5_LOCK` is held.
        let rc = unsafe {
            atome_h5_dataset_info(
                self.fid,
                cstr.as_ptr(),
                &raw mut ndims,
                dims.as_mut_ptr(),
                16,
                &raw mut total_len,
            )
        };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to inspect HDF5 dataset '{h5_path}'"
            )));
        }
        let max_elems_u64 = usize_to_u64(MAX_DATASET_ELEMS)?;
        if total_len > max_elems_u64 {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' element count {total_len} exceeds MAX_DATASET_ELEMS ({MAX_DATASET_ELEMS})"
            )));
        }
        let ndims_usize = usize::try_from(ndims).map_err(|_| {
            SolverErr::InvalidInput(format!("HDF5 dataset '{h5_path}' negative ndims ({ndims})"))
        })?;
        if ndims_usize > dims.len() {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' rank {ndims_usize} exceeds 16"
            )));
        }
        let mut shape = Vec::with_capacity(ndims_usize);
        for &d in &dims[..ndims_usize] {
            shape.push(u64_to_usize(d)?);
        }
        Ok((shape, u64_to_usize(total_len)?))
    }

    pub(crate) fn read_f64_vec(&self, h5_path: &str) -> Result<(Vec<usize>, Vec<f64>), SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0.0_f64; len];
        let _guard = lock_hdf5();
        // SAFETY: `buf` is allocated with exactly `len` elements matching `expected_len` and `HDF5_LOCK` is held.
        let rc =
            unsafe { atome_h5_read_f64(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), expected_len) };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to read f64 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    pub(crate) fn read_f64_shaped(
        &self,
        h5_path: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f64>, SolverErr> {
        let (shape, buf) = self.read_f64_vec(h5_path)?;
        if shape != expected_shape {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        Ok(buf)
    }

    pub(crate) fn read_f64_scalar(&self, h5_path: &str) -> Result<f64, SolverErr> {
        let (shape, buf) = self.read_f64_vec(h5_path)?;
        if !(shape.is_empty() || shape == [1]) || buf.len() != 1 {
            return Err(SolverErr::InvalidInput(format!(
                "expected scalar f64 ([] or [1]) at '{h5_path}', got shape {shape:?} (len={})",
                buf.len()
            )));
        }
        Ok(buf[0])
    }

    pub(crate) fn read_u32_vec(&self, h5_path: &str) -> Result<(Vec<usize>, Vec<u32>), SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u32; len];
        let _guard = lock_hdf5();
        // SAFETY: `buf` is allocated with exactly `len` elements matching `expected_len` and `HDF5_LOCK` is held.
        let rc =
            unsafe { atome_h5_read_u32(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), expected_len) };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to read u32 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    pub(crate) fn read_u32_shaped(
        &self,
        h5_path: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<u32>, SolverErr> {
        let (shape, buf) = self.read_u32_vec(h5_path)?;
        if shape != expected_shape {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        Ok(buf)
    }

    pub(crate) fn read_u32_scalar(&self, h5_path: &str) -> Result<u32, SolverErr> {
        let (shape, buf) = self.read_u32_vec(h5_path)?;
        if !(shape.is_empty() || shape == [1]) || buf.len() != 1 {
            return Err(SolverErr::InvalidInput(format!(
                "expected scalar u32 ([] or [1]) at '{h5_path}', got shape {shape:?} (len={})",
                buf.len()
            )));
        }
        Ok(buf[0])
    }

    pub(crate) fn read_u8_vec(&self, h5_path: &str) -> Result<(Vec<usize>, Vec<u8>), SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let expected_len = usize_to_u64(len)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u8; len];
        let _guard = lock_hdf5();
        // SAFETY: `buf` is allocated with exactly `len` elements matching `expected_len` and `HDF5_LOCK` is held.
        let rc =
            unsafe { atome_h5_read_u8(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), expected_len) };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to read u8 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    pub(crate) fn read_i64_scalar(&self, h5_path: &str) -> Result<i64, SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        if !(shape.is_empty() || shape == [1]) || len != 1 {
            return Err(SolverErr::InvalidInput(format!(
                "expected scalar int ([] or [1]) at '{h5_path}', got shape {shape:?} (len={len})"
            )));
        }
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
        let mut val64: i64 = 0;
        // SAFETY: `val64` points to a valid initialized `i64` for length 1; `HDF5_LOCK` is held.
        if unsafe { atome_h5_read_i64(self.fid, cstr.as_ptr(), &raw mut val64, 1) } == 0 {
            return Ok(val64);
        }
        let mut val32: i32 = 0;
        // SAFETY: `val32` points to a valid initialized `i32` for length 1; `HDF5_LOCK` is held.
        if unsafe { atome_h5_read_i32(self.fid, cstr.as_ptr(), &raw mut val32, 1) } == 0 {
            return Ok(i64::from(val32));
        }
        Err(SolverErr::InvalidInput(format!(
            "failed to read signed integer scalar dataset '{h5_path}'"
        )))
    }
}

#[cfg(test)]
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

#[cfg(test)]
pub(crate) fn create_mock_openmc_sp(path: &Path, spec: MockOpenMcSp<'_>) -> Result<(), SolverErr> {
    let s = path
        .to_str()
        .ok_or_else(|| SolverErr::InvalidInput("non-UTF8 test HDF5 path".to_string()))?;
    let cstr = CString::new(s)
        .map_err(|_| SolverErr::InvalidInput("interior NUL in test HDF5 path".to_string()))?;
    let _guard = lock_hdf5();
    let ptr = if spec.results.is_empty() {
        std::ptr::null()
    } else {
        spec.results.as_ptr()
    };
    // SAFETY: `cstr` is NUL-terminated, `ptr` is valid for `n_bins * n_scores * 2` doubles (or null when zero), and `HDF5_LOCK` is held.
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
    if rc != 0 {
        return Err(SolverErr::InvalidInput(
            "failed to create mock OpenMC statepoint".to_string(),
        ));
    }
    Ok(())
}

impl Drop for Hdf5File {
    fn drop(&mut self) {
        if self.fid >= 0 {
            let _guard = lock_hdf5();
            // SAFETY: `self.fid` is a valid non-negative HDF5 handle owned exclusively by `self` and closed once on drop.
            unsafe {
                let _ = atome_h5_close(self.fid);
            }
        }
    }
}
