// SPDX-License-Identifier: MIT

//! Dynamic CUDA device capability detection, NVRTC architecture flags, and ECC safety checks.

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::CudaError;

// - structures section                                                               - //

/// CUDA compute capability pair `(major, minor)` queried dynamically from the active context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArch {
    /// Compute capability major version (e.g. `12` for Blackwell RTX).
    pub major: i32,
    /// Compute capability minor version (e.g. `0` for RTX 5090 / RTX PRO 6000 Blackwell).
    pub minor: i32,
}

impl GpuArch {
    // constants
    /// Canonical workstation/consumer Blackwell RTX compute capability (`sm_120`).
    pub const BLACKWELL_RTX: Self = Self {
        major: 12,
        minor: 0,
    };
    /// Canonical Hopper datacenter compute capability (`sm_90`).
    pub const HOPPER: Self = Self { major: 9, minor: 0 };

    // functions
    /// Formats the target `sm_{major}{minor}` identifier (e.g. `"sm_120"`).
    #[must_use]
    pub fn sm_tag(self) -> String {
        format!("sm_{}{}", self.major, self.minor)
    }

    /// Formats the NVRTC virtual architecture flag (`--gpu-architecture=compute_{major}{minor}`).
    #[must_use]
    pub fn nvrtc_arch_flag(self) -> String {
        format!("--gpu-architecture=compute_{}{}", self.major, self.minor)
    }

    /// Returns `true` when running on consumer/workstation Blackwell RTX (`sm_120`).
    #[must_use]
    pub fn is_blackwell_rtx(self) -> bool {
        self.major == 12 && self.minor == 0
    }

    /// Returns `true` on `1:64`-FP64 consumer/workstation architectures (`sm_75`, `sm_89`,
    /// `sm_120`) where multi-slice `INT8` Tensor-Core/`IDP4A` Ozaki emulation outperforms
    /// native FP64; returns `false` on `1:2`-FP64 datacenter GPUs (`sm_80`, `sm_90`, `sm_100`).
    #[must_use]
    pub fn prefers_ozaki_int8(self) -> bool {
        matches!((self.major, self.minor), (7, 5) | (8, 6 | 9) | (12, 0 | 1))
    }
}

/// Hardware device provenance and ECC status queried at CUDA context startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDeviceInfo {
    /// CUDA device ordinal.
    pub ordinal: usize,
    /// Human-readable device name reported by the CUDA driver.
    pub name: String,
    /// Dynamically queried compute capability (`sm_120` on Blackwell RTX).
    pub arch: GpuArch,
    /// Whether GDDR7/HBM ECC memory protection is active on this device.
    pub ecc_enabled: bool,
    /// Host NVIDIA driver version tag (or `"dynamic-loading"`).
    pub driver_version: String,
    /// Host CUDA toolkit/runtime version tag (or `"dynamic-loading"`).
    pub cuda_version: String,
    /// Total device memory capacity `[bytes]`.
    pub total_vram_bytes: usize,
}

impl GpuDeviceInfo {
    // functions
    /// Returns a diagnostic warning if ECC memory is disabled on scientific FP64 runs.
    #[must_use]
    pub fn ecc_warning(&self) -> Option<String> {
        if self.ecc_enabled {
            None
        } else {
            Some(format!(
                "GPU {} ({}, {}): ECC is DISABLED; enable ECC for long FP64 scientific runs to guard against silent memory bit-flips",
                self.ordinal,
                self.name,
                self.arch.sm_tag()
            ))
        }
    }
}

// - functions section                                                                - //

/// Whether the dynamically loaded CUDA driver and NVRTC libraries can be found. `cudarc` panics on
/// first use when a library is missing, so callers check this before touching the driver.
#[cfg(feature = "cuda")]
#[must_use]
#[allow(
    unsafe_code,
    reason = "cudarc exposes its library probes as unsafe fns; they only try dlopen candidates"
)]
pub fn cuda_libraries_present() -> bool {
    // ------------------------------------ UNSAFE ------------------------------------ //
    // SAFETY: `is_culib_present` only attempts to `dlopen` `libcuda` and reports success;
    // it dereferences nothing and has no preconditions.
    let driver_ok = unsafe { cudarc::driver::sys::is_culib_present() };
    // ------------------------------------ UNSAFE ------------------------------------ //
    if !driver_ok {
        return false;
    }
    // ------------------------------------ UNSAFE ------------------------------------ //
    // SAFETY: `is_culib_present` only attempts to `dlopen` `libnvrtc` and reports success;
    // it dereferences nothing and has no preconditions.
    unsafe { cudarc::nvrtc::sys::is_culib_present() }
    // ------------------------------------ UNSAFE ------------------------------------ //
}

// - structures section                                                               - //

/// Live `cudarc` driver runtime handle initialized via dynamic loading (`--features cuda`).
#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
pub struct CudaRuntime {
    ctx: Arc<cudarc::driver::CudaContext>,
    /// Device provenance and ECC state sampled during context initialization.
    pub info: GpuDeviceInfo,
}

#[cfg(feature = "cuda")]
impl CudaRuntime {
    // constructors
    /// Dynamically binds to `libcuda.so`, initializes CUDA device `ordinal`, queries compute
    /// capability and ECC state, and fails cleanly if no CUDA driver/device is present.
    ///
    /// # Errors
    /// Returns [`CudaError::Device`] if dynamic CUDA initialization or queries fail.
    pub fn try_init(ordinal: usize) -> Result<Self, CudaError> {
        if !cuda_libraries_present() {
            return Err(CudaError::Device(
                "CUDA driver (libcuda) or NVRTC library not found".to_owned(),
            ));
        }
        let ctx = cudarc::driver::CudaContext::new(ordinal).map_err(|e| {
            CudaError::Device(format!("CUDA init ordinal {ordinal}: {e:?}"))
        })?;
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| CudaError::Device(format!("CUDA compute_capability: {e:?}")))?;
        let name = ctx
            .name()
            .map_err(|e| CudaError::Device(format!("CUDA device name: {e:?}")))?;
        let total_vram_bytes = ctx
            .total_mem()
            .map_err(|e| CudaError::Device(format!("CUDA total_mem: {e:?}")))?;
        let ecc_flag = ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ECC_ENABLED,
            )
            .map_err(|e| CudaError::Device(format!("CUDA ecc attribute: {e:?}")))?;
        let mut cuda_ver_int = 0_i32;
        #[allow(
            unsafe_code,
            reason = "read-only CUDA driver API version query via dynamically loaded libcuda"
        )]
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `cuda_ver_int` is a valid, aligned, exclusively borrowed local `i32`
        // passed by raw pointer for `cuDriverGetVersion` to write a single version integer.
        let ver_res = unsafe {
            cudarc::driver::sys::cuDriverGetVersion(std::ptr::addr_of_mut!(cuda_ver_int))
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        let cuda_version = if ver_res == cudarc::driver::sys::CUresult::CUDA_SUCCESS
            && cuda_ver_int > 0
        {
            format!("{}.{}", cuda_ver_int / 1000, (cuda_ver_int % 1000) / 10)
        } else {
            "dynamic-loading".to_owned()
        };
        let (smi_driver, _) =
            crate::telemetry::query_nvidia_smi_driver_and_power(ordinal);
        let driver_version = smi_driver.unwrap_or_else(|| "dynamic-loading".to_owned());
        let info = GpuDeviceInfo {
            ordinal,
            name,
            arch: GpuArch { major, minor },
            ecc_enabled: ecc_flag != 0,
            driver_version,
            cuda_version,
            total_vram_bytes,
        };
        Ok(Self { ctx, info })
    }

    // functions
    /// Returns a reference to the underlying dynamically loaded `CudaContext`.
    #[must_use]
    pub fn context(&self) -> &Arc<cudarc::driver::CudaContext> {
        &self.ctx
    }

    /// Synchronizes the CUDA context and trims the default stream-ordered memory pool
    /// so freed device buffers are immediately reflected by `cuMemGetInfo`.
    pub fn trim_mem_pool(&self) {
        let _ = self.ctx.synchronize();
        let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
        #[allow(
            unsafe_code,
            reason = "query CUDA default device memory pool handle via dynamically loaded libcuda"
        )]
        // ---------------------------------- UNSAFE ---------------------------------- //
        // SAFETY: `pool` is a valid aligned local out-pointer for `cuDeviceGetDefaultMemPool`
        // on the synchronized owning context's CUDA device.
        let res = unsafe {
            cudarc::driver::sys::cuDeviceGetDefaultMemPool(
                std::ptr::addr_of_mut!(pool),
                self.ctx.cu_device(),
            )
        };
        // ---------------------------------- UNSAFE ---------------------------------- //
        if res == cudarc::driver::sys::CUresult::CUDA_SUCCESS && !pool.is_null() {
            #[allow(
                unsafe_code,
                reason = "trim CUDA default device memory pool via dynamically loaded libcuda"
            )]
            // -------------------------------- UNSAFE -------------------------------- //
            // SAFETY: `pool` is a non-null handle returned by `cuDeviceGetDefaultMemPool`
            // after synchronizing the owning context.
            let _ = unsafe { cudarc::driver::sys::cuMemPoolTrimTo(pool, 0) };
            // -------------------------------- UNSAFE -------------------------------- //
        }
    }
}
