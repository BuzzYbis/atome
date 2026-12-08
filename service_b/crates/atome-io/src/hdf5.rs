use std::ffi::CString;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Mutex;

use atome_data::SolverErr;

/// Safe upper bound on elements read from a single HDF5 dataset (512 MiB for `f64`).
pub const MAX_DATASET_ELEMS: usize = 64 * 1024 * 1024;

/// Global mutex serializing all calls into `libhdf5` (not guaranteed thread-safe).
static HDF5_LOCK: Mutex<()> = Mutex::new(());

fn lock_hdf5() -> std::sync::MutexGuard<'static, ()> {
    HDF5_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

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
}

pub struct Hdf5File {
    fid: i64,
    /// Opt out of `Send` and `Sync` because `libhdf5` handles are not thread-safe.
    _not_send_sync: PhantomData<*const ()>,
}

impl Hdf5File {
    pub fn open_readonly(path: &Path) -> Result<Self, SolverErr> {
        let s = path
            .to_str()
            .ok_or_else(|| SolverErr::InvalidInput("non-UTF8 HDF5 path".to_string()))?;
        let cstr = CString::new(s)
            .map_err(|_| SolverErr::InvalidInput("interior NUL in HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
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
    pub fn fstat_identity(&self) -> Result<(u64, u64, u64), SolverErr> {
        let mut dev: u64 = 0;
        let mut ino: u64 = 0;
        let mut size: u64 = 0;
        let _guard = lock_hdf5();
        let rc = unsafe { atome_h5_file_stat(self.fid, &mut dev, &mut ino, &mut size) };
        if rc != 0 {
            return Err(SolverErr::IntegrityError(
                "failed to fstat open HDF5 file descriptor".to_string(),
            ));
        }
        Ok((dev, ino, size))
    }

    pub fn exists(&self, h5_path: &str) -> Result<bool, SolverErr> {
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let _guard = lock_hdf5();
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
        let rc = unsafe {
            atome_h5_dataset_info(
                self.fid,
                cstr.as_ptr(),
                &mut ndims,
                dims.as_mut_ptr(),
                16,
                &mut total_len,
            )
        };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to inspect HDF5 dataset '{h5_path}'"
            )));
        }
        if total_len > MAX_DATASET_ELEMS as u64 {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' element count {total_len} exceeds MAX_DATASET_ELEMS ({MAX_DATASET_ELEMS})"
            )));
        }
        let mut shape = Vec::with_capacity(ndims as usize);
        for &d in &dims[..ndims as usize] {
            let dim = usize::try_from(d).map_err(|_| {
                SolverErr::InvalidInput(format!("HDF5 dataset '{h5_path}' dimension overflow"))
            })?;
            shape.push(dim);
        }
        Ok((shape, total_len as usize))
    }

    pub fn read_f64_vec(&self, h5_path: &str) -> Result<(Vec<usize>, Vec<f64>), SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0.0_f64; len];
        let _guard = lock_hdf5();
        let rc =
            unsafe { atome_h5_read_f64(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), len as u64) };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to read f64 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    pub fn read_f64_shaped(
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

    pub fn read_f64_scalar(&self, h5_path: &str) -> Result<f64, SolverErr> {
        let (shape, buf) = self.read_f64_vec(h5_path)?;
        if !(shape.is_empty() || shape == [1]) || buf.len() != 1 {
            return Err(SolverErr::InvalidInput(format!(
                "expected scalar f64 ([] or [1]) at '{h5_path}', got shape {shape:?} (len={})",
                buf.len()
            )));
        }
        Ok(buf[0])
    }

    pub fn read_u32_vec(&self, h5_path: &str) -> Result<(Vec<usize>, Vec<u32>), SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u32; len];
        let _guard = lock_hdf5();
        let rc =
            unsafe { atome_h5_read_u32(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), len as u64) };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to read u32 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    pub fn read_u32_shaped(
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

    pub fn read_u32_scalar(&self, h5_path: &str) -> Result<u32, SolverErr> {
        let (shape, buf) = self.read_u32_vec(h5_path)?;
        if !(shape.is_empty() || shape == [1]) || buf.len() != 1 {
            return Err(SolverErr::InvalidInput(format!(
                "expected scalar u32 ([] or [1]) at '{h5_path}', got shape {shape:?} (len={})",
                buf.len()
            )));
        }
        Ok(buf[0])
    }

    pub fn read_u8_vec(&self, h5_path: &str) -> Result<(Vec<usize>, Vec<u8>), SolverErr> {
        let (shape, len) = self.dataset_info(h5_path)?;
        let cstr = CString::new(h5_path)
            .map_err(|_| SolverErr::InvalidInput("invalid HDF5 path".to_string()))?;
        let mut buf = vec![0_u8; len];
        let _guard = lock_hdf5();
        let rc = unsafe { atome_h5_read_u8(self.fid, cstr.as_ptr(), buf.as_mut_ptr(), len as u64) };
        if rc != 0 {
            return Err(SolverErr::InvalidInput(format!(
                "failed to read u8 dataset '{h5_path}'"
            )));
        }
        Ok((shape, buf))
    }

    #[allow(dead_code)]
    pub fn read_u8_shaped(
        &self,
        h5_path: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<u8>, SolverErr> {
        let (shape, buf) = self.read_u8_vec(h5_path)?;
        if shape != expected_shape {
            return Err(SolverErr::InvalidInput(format!(
                "HDF5 dataset '{h5_path}' shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        Ok(buf)
    }
}

impl Drop for Hdf5File {
    fn drop(&mut self) {
        if self.fid >= 0 {
            let _guard = lock_hdf5();
            unsafe {
                let _ = atome_h5_close(self.fid);
            }
        }
    }
}
