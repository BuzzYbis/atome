// SPDX-License-Identifier: MIT

//! Self-contained synthetic physics demo runners (`viz`, `eigen`, `deplete`, `th`, `transient`).

use std::path::PathBuf;

use atome_data::{CsrMatrixF64, MacroXsField, VtkGeometryData};
use atome_kernel::cast::usize_to_f64;
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter, UnstructuredMeshView, VtkCellType};

pub(crate) mod depletion;
pub(crate) mod th;
pub(crate) mod transient;
pub(crate) mod transport;

pub use depletion::run_deplete_demo;
pub(crate) use depletion::{
    demo_deplete_bundle, deplete_demo_dims, pack_zone_macro_xs,
    run_deplete_demo_with_config,
};
pub use th::run_th_demo;
pub(crate) use th::{
    ThDemoMesh, ThScaleSpec, build_th_cell_state, build_th_demo_channels,
    build_th_demo_channels_with_spec, build_th_demo_mesh, build_th_demo_mesh_with_spec,
    demo_th_bundle, extract_th_q_cells, pack_th_cell_macro_xs, run_th_demo_with_config,
};
pub use transient::{run_kgh_bench, run_transient_demo};
pub(crate) use transport::{
    demo_two_group_hexz_xs, eigen_demo_dims, run_solve_eigen_demo_with_config,
    run_viz_demo_with_config, viz_demo_dims,
};
pub use transport::{run_solve_eigen_demo, run_viz_demo};

// - enumerations section                                                             - //
/// Resolution preset for internal demo and profiling drivers (`Fast` smoke vs. `Fine` reference).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemoScale {
    Fast,
    Fine,
}

// - functions section                                                                - //
/// Generates `n + 1` uniformly spaced grid edges spanning `[0.0, max_cm]` `[cm]`.
pub(crate) fn uniform_edges(max_cm: f64, n: usize) -> Vec<f64> {
    (0..=n)
        .map(|i| usize_to_f64(i) * max_cm / usize_to_f64(n))
        .collect()
}

/// Converts `VtkGeometryData` cell codes and pushes one timestep into `writer`.
pub(crate) fn write_vtk_mesh(
    writer: &mut PvdSeriesWriter,
    timestep: f64,
    geom: &VtkGeometryData,
    fields: &[CellFieldView<'_>],
) -> Result<PathBuf, String> {
    let cell_types: Vec<VtkCellType> = geom
        .cell_types
        .iter()
        .map(|&code| VtkCellType::from_vtk_code(code).map_err(|e| format!("{e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let view = UnstructuredMeshView {
        points: &geom.points,
        connectivity: &geom.connectivity,
        offsets: &geom.offsets,
        cell_types: &cell_types,
    };
    writer
        .push_step(timestep, &view, fields)
        .map_err(|e| format!("VTK write error: {e}"))
}

/// Builds a synthetic 1-group `MacroXsField` for fixed-source `SP3` visualization demos.
pub(crate) fn demo_xs_from_regions(regions: &[usize]) -> MacroXsField {
    let n_cells = regions.len();
    let mut sig_t = Vec::with_capacity(n_cells);
    let mut sig_tr = Vec::with_capacity(n_cells);
    let mut sig_t2 = Vec::with_capacity(n_cells);
    let mut d0 = Vec::with_capacity(n_cells);
    let mut d2 = Vec::with_capacity(n_cells);
    let mut sig_a = Vec::with_capacity(n_cells);
    let mut sig_s0_cells = Vec::with_capacity(n_cells);

    for &reg in regions {
        let (st, ss0, st2, dd0, dd2) = match reg {
            0 => (0.28, 0.24, 0.27, 1.35, 0.90), // MOX inner core
            _ => (0.34, 0.30, 0.33, 1.15, 0.78), // Blanket / outer zone
        };
        sig_t.push(st);
        sig_tr.push(1.0 / (3.0 * dd0));
        sig_t2.push(st2);
        d0.push(dd0);
        d2.push(dd2);
        sig_a.push(st - ss0);
        sig_s0_cells.push(std::sync::Arc::new(CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![ss0],
        }));
    }

    MacroXsField::from_cell_arrays(
        n_cells,
        1,
        0,
        atome_data::MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f: vec![0.0; n_cells],
            kappa_prompt_sig_f: vec![0.0; n_cells],
            kappa_decay_sig_f: vec![0.0; n_cells],
            chi: vec![1.0; n_cells],
            chi_p: vec![1.0; n_cells],
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: vec![1e-8; n_cells],
            sig_s0: sig_s0_cells,
        },
    )
    .unwrap_or_else(|_| MacroXsField::with_capacity(0, 0, 1, 0))
}
