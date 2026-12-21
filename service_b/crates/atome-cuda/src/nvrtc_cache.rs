// SPDX-License-Identifier: MIT

//! Disk-backed NVRTC PTX cache keyed by the SHA-256 of the full compilation request: compute
//! architecture, NVRTC toolkit version, every NVRTC option, and the CUDA C++ source.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::CudaError;
use sha2::{Digest, Sha256};

use crate::context::GpuArch;

// - constants section                                                                - //

/// Version tag mixed into every cache key: bump it whenever the key or file format changes so
/// stale entries are never reused.
const PTX_CACHE_SCHEMA: &str = "atome-ptx-cache-v3";

// - statics section                                                                  - //

/// Monotonic intra-process counter giving every atomic temp file a unique name across threads.
static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

// - functions section                                                                - //

/// Queries the active NVRTC `(major, minor)` version tag for cache-key provenance (`--features cuda`).
#[cfg(feature = "cuda")]
fn active_nvrtc_version_tag() -> String {
    #[allow(
        unsafe_code,
        reason = "cudarc exposes its NVRTC library probe as an unsafe fn; it only checks dlopen"
    )]
    // ------------------------------------ UNSAFE ------------------------------------ //
    // SAFETY: `is_culib_present` only attempts to `dlopen` `libnvrtc` and reports success;
    // it dereferences nothing and has no preconditions.
    let present = unsafe { cudarc::nvrtc::sys::is_culib_present() };
    // ------------------------------------ UNSAFE ------------------------------------ //
    if !present {
        return "nvrtc-absent".to_owned();
    }
    let mut major = 0_i32;
    let mut minor = 0_i32;
    #[allow(
        unsafe_code,
        reason = "read-only NVRTC version query into valid local out-pointers"
    )]
    // ------------------------------------ UNSAFE ------------------------------------ //
    // SAFETY: `libnvrtc` is present and `major`/`minor` are valid aligned local `i32`s
    // exclusively borrowed for the duration of the `nvrtcVersion` call.
    let res = unsafe {
        cudarc::nvrtc::sys::nvrtcVersion(
            std::ptr::addr_of_mut!(major),
            std::ptr::addr_of_mut!(minor),
        )
    };
    // ------------------------------------ UNSAFE ------------------------------------ //
    if res == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS && major > 0 {
        format!("nvrtc-{major}.{minor}")
    } else {
        "nvrtc-unknown".to_owned()
    }
}

/// Returns `"nvrtc-host"` when compiled without `--features cuda`.
#[cfg(not(feature = "cuda"))]
fn active_nvrtc_version_tag() -> String {
    "nvrtc-host".to_owned()
}

// - structures section                                                               - //

/// Persistent PTX disk cache avoiding repeated NVRTC JIT compilation across sessions.
///
/// The key covers everything that changes the generated PTX: the target architecture, the active
/// NVRTC toolkit version, the complete NVRTC option list (macros such as an FP32-preconditioner
/// switch included), and the kernel source.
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
    /// Full NVRTC option list for `arch`: `--gpu-architecture=compute_XY`, `--std=c++20`,
    /// followed by `extra`.
    #[must_use]
    pub fn nvrtc_options(arch: GpuArch, extra: &[String]) -> Vec<String> {
        let mut opts = Vec::with_capacity(extra.len() + 2);
        opts.push(arch.nvrtc_arch_flag());
        opts.push("--std=c++20".to_owned());
        opts.extend(extra.iter().cloned());
        opts
    }

    /// Deterministic 64-char hex SHA-256 of the cache schema tag, active NVRTC version, `arch`,
    /// every entry of `options` (length-prefixed, so option boundaries are unambiguous) and
    /// `kernel_src`.
    #[must_use]
    pub fn cache_key(arch: GpuArch, options: &[String], kernel_src: &str) -> String {
        Self::cache_key_with_nvrtc(arch, &active_nvrtc_version_tag(), options, kernel_src)
    }

    /// Deterministic 64-char hex SHA-256 with an explicit NVRTC version tag (testable on hosts
    /// without NVRTC installed).
    #[must_use]
    pub fn cache_key_with_nvrtc(
        arch: GpuArch,
        nvrtc_version: &str,
        options: &[String],
        kernel_src: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(PTX_CACHE_SCHEMA.as_bytes());
        hasher.update(b"\0");
        hasher.update(nvrtc_version.as_bytes());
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
    /// Returns [`CudaError::Nvrtc`] if an existing cache file cannot be read or is empty.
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
            CudaError::Nvrtc(format!("PTX cache read {}: {e}", path.display()))
        })?;
        if content.trim().is_empty() {
            return Err(CudaError::Nvrtc(format!(
                "PTX cache entry {} is empty",
                path.display()
            )));
        }
        Ok(Some(content))
    }

    /// Stores compiled PTX text on disk atomically using a per-call unique temporary file
    /// (`pid` + atomic nonce) followed by rename, preventing both cross-process and intra-process
    /// multi-thread temp-file collisions.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] on empty PTX, or [`CudaError::Nvrtc`] on I/O failure.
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
            .map_err(|e| CudaError::Nvrtc(format!("PTX cache mkdir: {e}")))?;
        let path = self.ptx_path(arch, kernel_name, options, kernel_src);
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("ptx.tmp.{}.{nonce}", std::process::id()));
        fs::write(&tmp, ptx_src).map_err(|e| {
            CudaError::Nvrtc(format!("PTX cache write {}: {e}", tmp.display()))
        })?;
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(CudaError::Nvrtc(format!(
                "PTX cache rename {}: {e}",
                path.display()
            )));
        }
        Ok(path)
    }

    /// Returns `(ptx_src, cache_hit)` using disk cache or compiles `kernel_src` with NVRTC
    /// (`--gpu-architecture=compute_{major}{minor}`, `--std=c++20`, plus `extra_options`), then
    /// caches it (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::Nvrtc`] if NVRTC compilation or cache I/O fails.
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
                CudaError::Nvrtc(format!("NVRTC compile {kernel_name}: {e:?}"))
            })?;
        let ptx_src = ptx.to_src();
        let _ = self.store_cached(arch, kernel_name, &options, kernel_src, &ptx_src)?;
        Ok((ptx_src, false))
    }

    /// Returns cached PTX or compiles `kernel_src` with NVRTC using
    /// `--gpu-architecture=compute_{major}{minor}`, `--std=c++20`, plus `extra_options`, then
    /// caches it (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::Nvrtc`] if NVRTC compilation or cache I/O fails.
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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests verify concurrent cache writes and key sensitivity"
)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_varies_with_nvrtc_version() {
        let arch = GpuArch::BLACKWELL_RTX;
        let opts = PtxDiskCache::nvrtc_options(arch, &[]);
        let k1 = PtxDiskCache::cache_key_with_nvrtc(arch, "nvrtc-12.8", &opts, "k");
        let k2 = PtxDiskCache::cache_key_with_nvrtc(arch, "nvrtc-13.0", &opts, "k");
        assert_ne!(k1, k2);
    }

    #[test]
    fn store_cached_is_safe_under_concurrent_threads() {
        let dir = std::env::temp_dir()
            .join(format!("atome_cuda_ptx_conc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cache = PtxDiskCache::new(&dir);
        let arch = GpuArch::BLACKWELL_RTX;
        let opts = PtxDiskCache::nvrtc_options(arch, &[]);
        let src = "extern \"C\" __global__ void k() {}";
        let ptx = ".version 8.7\n.target sm_120\n";
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let c = cache.clone();
                    let o = opts.clone();
                    s.spawn(move || c.store_cached(arch, "conc", &o, src, ptx))
                })
                .collect();
            for h in handles {
                assert!(h.join().unwrap().is_ok());
            }
        });
        assert_eq!(
            cache
                .load_cached(arch, "conc", &opts, src)
                .unwrap()
                .as_deref(),
            Some(ptx)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
