//! Feature-gated (`--features cuda`) CLI diagnostics and M8b scaffold checks.

use std::process::ExitCode;

use atome_cuda::{
    CudaRuntime, GpuNeutronicsStrategy, GpuRunConfig, MAX_M8B_VRAM_BYTES, estimate_core_vram_bytes,
};
use atome_data::GpuBufferLayout;
use atome_kernel::cast::usize_to_f64;

pub(crate) fn dispatch_cuda_probe() -> ExitCode {
    let layout = match GpuBufferLayout::single_core(33, 220_560, 2) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cuda-probe layout error: {e:?}");
            return ExitCode::from(1);
        }
    };
    let cfg = GpuRunConfig::default();
    let vram_est = estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap_or(0);
    println!(
        "atome-cuda ready: strategy={:?} batch_size={} precond_f32={} gmres_m={} est_33g_220k_vram_mib={:.1} budget_mib={:.1}",
        GpuNeutronicsStrategy::SingleGroupReusableBsrSp3Cmfd,
        cfg.batch_size,
        cfg.precond_f32,
        cfg.gmres_restart,
        usize_to_f64(vram_est) / (1024.0 * 1024.0),
        usize_to_f64(MAX_M8B_VRAM_BYTES) / (1024.0 * 1024.0)
    );
    match CudaRuntime::try_init(0) {
        Ok(rt) => {
            println!(
                "CUDA device 0: name='{}' arch={} nvrtc_flag='{}' ecc={} total_vram_mib={:.1}",
                rt.info.name,
                rt.info.arch.sm_tag(),
                rt.info.arch.nvrtc_arch_flag(),
                rt.info.ecc_enabled,
                usize_to_f64(rt.info.total_vram_bytes) / (1024.0 * 1024.0)
            );
            if let Some(warn) = rt.info.ecc_warning() {
                eprintln!("WARNING: {warn}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cuda-probe runtime unavailable on this host: {e:?}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use atome_cuda::{GpuArch, GpuRunConfig, MAX_M8B_VRAM_BYTES, estimate_core_vram_bytes};
    use atome_data::GpuBufferLayout;

    #[test]
    fn cuda_feature_gate_preserves_sm120_and_vram_contract() {
        assert_eq!(GpuArch::BLACKWELL_RTX.sm_tag(), "sm_120");
        assert_eq!(
            GpuArch::BLACKWELL_RTX.nvrtc_arch_flag(),
            "--gpu-architecture=compute_120"
        );
        let layout = GpuBufferLayout::single_core(33, 220_560, 2).unwrap();
        let cfg = GpuRunConfig::default();
        assert!(estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap() < MAX_M8B_VRAM_BYTES);
    }
}
