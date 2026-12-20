// SPDX-License-Identifier: MIT

//! Disk-backed NVRTC PTX cache keyed by the SHA-256 of the full compilation request: compute
//! architecture, every NVRTC option, and the CUDA C++ source.

use std::fs;
use std::path::{Path, PathBuf};

use crate::CudaError;
use sha2::{Digest, Sha256};

use crate::context::GpuArch;

// - constants section                                                                - //

/// Version tag mixed into every cache key: bump it whenever the key or file format changes so
/// stale entries are never reused.
const PTX_CACHE_SCHEMA: &str = "atome-ptx-cache-v2";

// - structures section                                                               - //

/// Persistent PTX disk cache avoiding repeated NVRTC JIT compilation across sessions.
///
/// The key covers everything that changes the generated PTX: the target architecture, the
/// complete NVRTC option list (macros such as an FP32-preconditioner switch included) and the
/// kernel source. PTX produced by an older NVRTC stays loadable by newer drivers (the driver
/// JIT-compiles older PTX ISA versions), so a toolkit upgrade can at worst reuse a valid but
/// older PTX; delete the cache directory to force recompilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxDiskCache {
    root: PathBuf,
}

impl PtxDiskCache {
    // constructors
    /// Creates a PTX disk cache handle rooted at `root`.
    #[must_use]
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    // functions
    /// Full NVRTC option list for `arch`: `--gpu-architecture=compute_XY` followed by `extra`.
    #[must_use]
    pub fn nvrtc_options(arch: GpuArch, extra: &[String]) -> Vec<String> {
        let mut opts = Vec::with_capacity(extra.len() + 1);
        opts.push(arch.nvrtc_arch_flag());
        opts.extend(extra.iter().cloned());
        opts
    }

    /// Deterministic 64-char hex SHA-256 of the cache schema tag, `arch`, every entry of
    /// `options` (length-prefixed, so option boundaries are unambiguous) and `kernel_src`.
    #[must_use]
    pub fn cache_key(arch: GpuArch, options: &[String], kernel_src: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(PTX_CACHE_SCHEMA.as_bytes());
        hasher.update(b"\0");
        hasher.update(arch.sm_tag().as_bytes());
        hasher.update(b"\0");
        for opt in options {
            hasher.update(opt.len().to_le_bytes());
            hasher.update(opt.as_bytes());
        }
        hasher.update(b"\0src\0");
        hasher.update(kernel_src.as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }

    /// Deterministic `.ptx` cache file path for `(arch, kernel_name, options, kernel_src)`.
    #[must_use]
    pub fn ptx_path(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        options: &[String],
        kernel_src: &str,
    ) -> PathBuf {
        let safe_name: String = kernel_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let key = Self::cache_key(arch, options, kernel_src);
        self.root
            .join(format!("{safe_name}_{}_{}.ptx", arch.sm_tag(), &key[..32]))
    }

    /// Loads previously cached PTX source from disk when present.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if an existing cache file cannot be read or is empty.
    pub fn load_cached(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        options: &[String],
        kernel_src: &str,
    ) -> Result<Option<String>, CudaError> {
        let path = self.ptx_path(arch, kernel_name, options, kernel_src);
        if !path.exists() {
            return Ok(None);
        }
        let content = fs::read_to_string(&path).map_err(|e| {
            CudaError::InvalidInput(format!("PTX cache read {}: {e}", path.display()))
        })?;
        if content.trim().is_empty() {
            return Err(CudaError::InvalidInput(format!(
                "PTX cache entry {} is empty",
                path.display()
            )));
        }
        Ok(Some(content))
    }

    /// Stores compiled PTX text on disk atomically (written to a temporary file in the cache
    /// directory, then renamed), so a crash or a concurrent writer never leaves a truncated
    /// entry that a later run would load. Returns the entry path.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if directory creation, writing or renaming fails.
    pub fn store_cached(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        options: &[String],
        kernel_src: &str,
        ptx_src: &str,
    ) -> Result<PathBuf, CudaError> {
        if ptx_src.trim().is_empty() {
            return Err(CudaError::InvalidInput(
                "refusing to cache empty PTX source".to_owned(),
            ));
        }
        fs::create_dir_all(&self.root)
            .map_err(|e| CudaError::InvalidInput(format!("PTX cache mkdir: {e}")))?;
        let path = self.ptx_path(arch, kernel_name, options, kernel_src);
        let tmp = path.with_extension(format!("ptx.tmp{}", std::process::id()));
        fs::write(&tmp, ptx_src).map_err(|e| {
            CudaError::InvalidInput(format!("PTX cache write {}: {e}", tmp.display()))
        })?;
        fs::rename(&tmp, &path).map_err(|e| {
            CudaError::InvalidInput(format!("PTX cache rename {}: {e}", path.display()))
        })?;
        Ok(path)
    }

    /// Returns `(ptx_src, cache_hit)` using disk cache or compiles `kernel_src` with NVRTC
    /// (`--gpu-architecture=compute_{major}{minor}` plus `extra_options`), then caches it
    /// (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if NVRTC compilation or cache I/O fails.
    #[cfg(feature = "cuda")]
    pub fn compile_or_load_ptx_with_hit(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        kernel_src: &str,
        extra_options: &[String],
    ) -> Result<(String, bool), CudaError> {
        let options = Self::nvrtc_options(arch, extra_options);
        if let Some(hit) = self.load_cached(arch, kernel_name, &options, kernel_src)? {
            return Ok((hit, true));
        }
        let opts = cudarc::nvrtc::CompileOptions {
            options: options.clone(),
            name: Some(kernel_name.to_owned()),
            ..cudarc::nvrtc::CompileOptions::default()
        };
        let ptx =
            cudarc::nvrtc::compile_ptx_with_opts(kernel_src, opts).map_err(|e| {
                CudaError::InvalidInput(format!("NVRTC compile {kernel_name}: {e:?}"))
            })?;
        let ptx_src = ptx.to_src();
        let _ = self.store_cached(arch, kernel_name, &options, kernel_src, &ptx_src)?;
        Ok((ptx_src, false))
    }

    /// Returns cached PTX or compiles `kernel_src` with NVRTC using
    /// `--gpu-architecture=compute_{major}{minor}` plus `extra_options`, then caches it
    /// (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if NVRTC compilation or cache I/O fails.
    #[cfg(feature = "cuda")]
    pub fn compile_or_load_ptx(
        &self,
        arch: GpuArch,
        kernel_name: &str,
        kernel_src: &str,
        extra_options: &[String],
    ) -> Result<String, CudaError> {
        self.compile_or_load_ptx_with_hit(arch, kernel_name, kernel_src, extra_options)
            .map(|(ptx, _)| ptx)
    }
}
