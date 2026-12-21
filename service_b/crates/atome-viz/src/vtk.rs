// SPDX-License-Identifier: MIT

//! Pure-Rust VTK XML `UnstructuredGrid` (`.vtu`) and `ParaView` Collection (`.pvd`) writer.
//!
//! Validates mesh topology, cell vertex arities, `Int32` VTK index limits, coordinate/field
//! finiteness, and XML 1.0 character legality before writing. Large ASCII arrays are formatted
//! in parallel line-aligned `rayon` chunks and emitted in order for byte-identical determinism.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::{VizError, cast};

// - constants section                                                                - //

/// Output lines formatted per parallel task when writing large ASCII data arrays.
const VTU_LINES_PER_TASK: usize = 2_048;
/// Maximum parallel tasks buffered in memory per streaming write wave (bounds peak RAM).
const VTU_TASKS_PER_WAVE: usize = 8;

// - functions section                                                                - //

/// Writes `items` as ASCII lines of `per_line` items each, formatted by `fmt_line` in bounded
/// parallel waves of whole lines and flushed in order, so bytes match a sequential loop exactly
/// without buffering the entire dataset in memory.
fn write_lines_par<T: Sync, W: Write>(
    w: &mut W,
    items: &[T],
    per_line: usize,
    bytes_per_item: usize,
    fmt_line: impl Fn(&mut String, &[T]) + Sync,
) -> std::io::Result<()> {
    let per_line = per_line.max(1);
    let task_items = per_line * VTU_LINES_PER_TASK;
    let wave_items = task_items * VTU_TASKS_PER_WAVE;
    for wave in items.chunks(wave_items) {
        // Align chunk boundaries to whole lines and flush each bounded wave in index order so
        // parallel formatting produces the exact same byte stream with O(1) peak buffer RAM.
        let bufs: Vec<String> = wave
            .par_chunks(task_items)
            .map(|task| {
                let mut buf =
                    String::with_capacity(task.len().saturating_mul(bytes_per_item));
                for line in task.chunks(per_line) {
                    fmt_line(&mut buf, line);
                }
                buf
            })
            .collect();
        for buf in &bufs {
            w.write_all(buf.as_bytes())?;
        }
    }
    Ok(())
}

// - enumerations section                                                             - //

/// Standard VTK unstructured cell type codes supported by Atome meshes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtkCellType {
    /// VTK linear triangle (`code = 5`).
    Triangle = 5,
    /// VTK convex/simple 2D polygon (`code = 7`).
    Polygon = 7,
    /// VTK linear quadrilateral (`code = 9`).
    Quad = 9,
    /// VTK 8-node hexahedron (`code = 12`).
    Hexahedron = 12,
    /// VTK 6-node triangular prism / wedge (`code = 13`).
    Wedge = 13,
    /// VTK 10-node pentagonal prism (`code = 15`).
    PentagonalPrism = 15,
    /// VTK 12-node hexagonal prism (`code = 16`).
    HexagonalPrism = 16,
}

impl VtkCellType {
    // functions
    /// Returns the VTK integer type code for this cell variant.
    #[must_use]
    pub const fn vtk_code(self) -> u8 {
        match self {
            Self::Triangle => 5,
            Self::Polygon => 7,
            Self::Quad => 9,
            Self::Hexahedron => 12,
            Self::Wedge => 13,
            Self::PentagonalPrism => 15,
            Self::HexagonalPrism => 16,
        }
    }

    /// Convert a raw VTK numeric cell type code into `VtkCellType`.
    ///
    /// # Errors
    /// Returns `VizError::InvalidData` if `code` is not one of the supported VTK cell codes.
    pub fn from_vtk_code(code: u8) -> Result<Self, VizError> {
        match code {
            5 => Ok(Self::Triangle),
            7 => Ok(Self::Polygon),
            9 => Ok(Self::Quad),
            12 => Ok(Self::Hexahedron),
            13 => Ok(Self::Wedge),
            15 => Ok(Self::PentagonalPrism),
            16 => Ok(Self::HexagonalPrism),
            other => Err(VizError::InvalidData(format!(
                "unsupported VTK cell type code {other}"
            ))),
        }
    }
}

/// Borrowed view over an unstructured mesh ready for VTK XML export.
pub struct UnstructuredMeshView<'a> {
    /// Vertex 3D coordinates `[x, y, z]` `[n_points]`.
    pub points: &'a [[f64; 3]],
    /// Flattened zero-based vertex connectivity indices.
    pub connectivity: &'a [u32],
    /// Cumulative end-offset into `connectivity` per cell `[n_cells]`.
    pub offsets: &'a [u32],
    /// Cell element types `[n_cells]`.
    pub cell_types: &'a [VtkCellType],
}

/// Borrowed view over a scalar cell-centered field exported into `<CellData>`.
pub struct CellFieldView<'a> {
    /// Field dataset attribute name in `<DataArray Name="...">`.
    pub name: &'a str,
    /// Cell-centered scalar values `[n_cells]`.
    pub values: &'a [f64],
}

/// Returns `true` if `ch` is permitted by the XML 1.0 `Char` production.
fn is_legal_xml_char(ch: char) -> bool {
    matches!(ch, '\t' | '\n' | '\r' | '\u{0020}'..='\u{007E}' | '\u{0080}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
}

/// Drops illegal XML 1.0 control characters and escapes XML markup entities.
fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if !is_legal_xml_char(ch) {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Validates VTK `Int32` limits, finite coordinates, monotonic offsets, cell arity,
/// connectivity bounds, and unique XML-legal finite cell fields before touching disk.
fn validate_vtu_inputs(
    mesh: &UnstructuredMeshView<'_>,
    fields: &[CellFieldView<'_>],
) -> Result<(), VizError> {
    let i32_max = cast::u32_to_usize(i32::MAX.cast_unsigned());
    if mesh.points.len() > i32_max
        || mesh.connectivity.len() > i32_max
        || mesh.cell_types.len() > i32_max
    {
        return Err(VizError::InvalidData(
            "VTU counts exceed Int32 limit (i32::MAX)".to_owned(),
        ));
    }
    for (pt_idx, p) in mesh.points.iter().enumerate() {
        if p.iter().any(|&c| !c.is_finite()) {
            return Err(VizError::InvalidData(format!(
                "non-finite VTU point coordinate at point {pt_idx}"
            )));
        }
    }
    let n_cells = mesh.cell_types.len();
    if mesh.offsets.len() != n_cells {
        return Err(VizError::InvalidData(format!(
            "offsets length ({}) != cell_types length ({n_cells})",
            mesh.offsets.len()
        )));
    }
    let mut prev_offset = 0usize;
    for (cell_idx, (&offset_u32, &cell_ty)) in
        mesh.offsets.iter().zip(mesh.cell_types.iter()).enumerate()
    {
        let offset = cast::u32_to_usize(offset_u32);
        if offset < prev_offset || offset > mesh.connectivity.len() {
            return Err(VizError::InvalidData(format!(
                "invalid cell offset {offset} at cell {cell_idx} (prev={prev_offset}, conn_len={})",
                mesh.connectivity.len()
            )));
        }
        let n_verts = offset - prev_offset;
        let arity_ok = match cell_ty {
            VtkCellType::Triangle => n_verts == 3,
            VtkCellType::Polygon => n_verts >= 3,
            VtkCellType::Quad => n_verts == 4,
            VtkCellType::Hexahedron => n_verts == 8,
            VtkCellType::Wedge => n_verts == 6,
            VtkCellType::PentagonalPrism => n_verts == 10,
            VtkCellType::HexagonalPrism => n_verts == 12,
        };
        if !arity_ok {
            return Err(VizError::InvalidData(format!(
                "cell {cell_idx} type {cell_ty:?} has invalid vertex count {n_verts}"
            )));
        }
        prev_offset = offset;
    }
    if n_cells > 0 && prev_offset != mesh.connectivity.len() {
        return Err(VizError::InvalidData(format!(
            "final cell offset ({prev_offset}) != connectivity length ({})",
            mesh.connectivity.len()
        )));
    }
    if n_cells == 0 && !mesh.connectivity.is_empty() {
        return Err(VizError::InvalidData(
            "non-empty connectivity with zero cells".to_owned(),
        ));
    }
    for &pt_idx in mesh.connectivity {
        if cast::u32_to_usize(pt_idx) >= mesh.points.len() {
            return Err(VizError::InvalidData(format!(
                "connectivity point index {pt_idx} out of bounds (points={})",
                mesh.points.len()
            )));
        }
    }
    let mut seen_names = HashSet::with_capacity(fields.len());
    for field in fields {
        if field.name.trim().is_empty() {
            return Err(VizError::InvalidData(
                "cell field name must not be empty".to_owned(),
            ));
        }
        if field.name.chars().any(|c| !is_legal_xml_char(c)) {
            return Err(VizError::InvalidData(format!(
                "cell field name '{}' contains illegal XML 1.0 control characters",
                field.name
            )));
        }
        if !seen_names.insert(field.name) {
            return Err(VizError::InvalidData(format!(
                "duplicate VTU cell field name '{}'",
                field.name
            )));
        }
        if field.values.len() != n_cells {
            return Err(VizError::InvalidData(format!(
                "field '{}' length ({}) != n_cells ({n_cells})",
                field.name,
                field.values.len()
            )));
        }
        if field.values.iter().any(|&v| !v.is_finite()) {
            return Err(VizError::InvalidData(format!(
                "field '{}' contains non-finite value",
                field.name
            )));
        }
    }
    Ok(())
}

/// Write a single `.vtu` XML `UnstructuredGrid` file containing cell geometry and scalar cell fields.
///
/// # Errors
/// Returns `VizError::InvalidData` if mesh connectivity, offsets, or cell field lengths are invalid,
/// or `VizError::Io` on file write failure.
pub fn write_vtu(
    path: &Path,
    mesh: &UnstructuredMeshView<'_>,
    fields: &[CellFieldView<'_>],
) -> Result<(), VizError> {
    validate_vtu_inputs(mesh, fields)?;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
    let n_points = mesh.points.len();
    let n_cells = mesh.cell_types.len();

    writeln!(w, "<?xml version=\"1.0\"?>")?;
    writeln!(
        w,
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
    )?;
    writeln!(w, "  <UnstructuredGrid>")?;
    writeln!(
        w,
        "    <Piece NumberOfPoints=\"{n_points}\" NumberOfCells=\"{n_cells}\">"
    )?;

    writeln!(w, "      <Points>")?;
    writeln!(
        w,
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">"
    )?;
    write_lines_par(&mut w, mesh.points, 1, 72, |buf, line| {
        for p in line {
            let _ = writeln!(buf, "          {:.12e} {:.12e} {:.12e}", p[0], p[1], p[2]);
        }
    })?;
    writeln!(w, "        </DataArray>")?;
    writeln!(w, "      </Points>")?;

    writeln!(w, "      <Cells>")?;
    writeln!(
        w,
        "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">"
    )?;
    write_lines_par(&mut w, mesh.connectivity, 16, 12, |buf, line| {
        buf.push_str("         ");
        for idx in line {
            let _ = write!(buf, " {idx}");
        }
        buf.push('\n');
    })?;
    writeln!(w, "        </DataArray>")?;

    writeln!(
        w,
        "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">"
    )?;
    write_lines_par(&mut w, mesh.offsets, 16, 12, |buf, line| {
        buf.push_str("         ");
        for off in line {
            let _ = write!(buf, " {off}");
        }
        buf.push('\n');
    })?;
    writeln!(w, "        </DataArray>")?;

    writeln!(
        w,
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">"
    )?;
    // Cell type codes are compact UInt8 integers, so sequential formatting avoids rayon overhead.
    for chunk in mesh.cell_types.chunks(16) {
        write!(w, "         ")?;
        for ty in chunk {
            write!(w, " {}", ty.vtk_code())?;
        }
        writeln!(w)?;
    }
    writeln!(w, "        </DataArray>")?;
    writeln!(w, "      </Cells>")?;

    writeln!(w, "      <CellData>")?;
    for field in fields {
        let escaped = xml_escape(field.name);
        writeln!(
            w,
            "        <DataArray type=\"Float64\" Name=\"{escaped}\" format=\"ascii\">"
        )?;
        write_lines_par(&mut w, field.values, 8, 22, |buf, line| {
            buf.push_str("         ");
            for val in line {
                let _ = write!(buf, " {val:.12e}");
            }
            buf.push('\n');
        })?;
        writeln!(w, "        </DataArray>")?;
    }
    writeln!(w, "      </CellData>")?;

    writeln!(w, "    </Piece>")?;
    writeln!(w, "  </UnstructuredGrid>")?;
    writeln!(w, "</VTKFile>")?;
    w.flush()?;
    Ok(())
}

/// Writes a length-prefixed (`u64` little-endian byte count) raw binary block into a VTK
/// `<AppendedData encoding="raw">` stream.
fn write_appended_block<W: Write>(
    w: &mut W,
    byte_len: u64,
    emit: impl FnOnce(&mut W) -> std::io::Result<()>,
) -> std::io::Result<()> {
    w.write_all(&byte_len.to_le_bytes())?;
    emit(w)
}

/// Streams raw binary appended payload blocks (points, connectivity, offsets, types, fields)
/// into an already-opened `<AppendedData encoding="raw">` element.
fn write_vtu_binary_payload<W: Write>(
    w: &mut W,
    mesh: &UnstructuredMeshView<'_>,
    fields: &[CellFieldView<'_>],
    sizes: (u64, u64, u64, u64, u64),
) -> std::io::Result<()> {
    let (pts_bytes, conn_bytes, off_bytes, types_bytes, field_bytes) = sizes;
    write_appended_block(w, pts_bytes, |out| {
        for p in mesh.points {
            out.write_all(&p[0].to_le_bytes())?;
            out.write_all(&p[1].to_le_bytes())?;
            out.write_all(&p[2].to_le_bytes())?;
        }
        Ok(())
    })?;
    write_appended_block(w, conn_bytes, |out| {
        for &idx in mesh.connectivity {
            out.write_all(&idx.to_le_bytes())?;
        }
        Ok(())
    })?;
    write_appended_block(w, off_bytes, |out| {
        for &off in mesh.offsets {
            out.write_all(&off.to_le_bytes())?;
        }
        Ok(())
    })?;
    write_appended_block(w, types_bytes, |out| {
        for &ty in mesh.cell_types {
            out.write_all(&[ty.vtk_code()])?;
        }
        Ok(())
    })?;
    for field in fields {
        write_appended_block(w, field_bytes, |out| {
            for &v in field.values {
                out.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Write a compact, streaming VTK XML `.vtu` file using `format="appended" encoding="raw"`
/// little-endian binary blocks (`header_type="UInt64"`), avoiding ASCII float formatting and
/// full-array RAM buffering on large 3D meshes.
///
/// # Errors
/// Returns `VizError::InvalidData` if mesh connectivity, offsets, or cell field lengths are
/// invalid, or `VizError::Io` on file write failure.
pub fn write_vtu_binary(
    path: &Path,
    mesh: &UnstructuredMeshView<'_>,
    fields: &[CellFieldView<'_>],
) -> Result<(), VizError> {
    validate_vtu_inputs(mesh, fields)?;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
    let n_points = mesh.points.len();
    let n_cells = mesh.cell_types.len();

    let to_u64 = |n: usize| -> Result<u64, VizError> {
        u64::try_from(n).map_err(|_| {
            VizError::InvalidData("VTU binary byte size overflow".to_owned())
        })
    };
    let pts_bytes = to_u64(n_points)?.checked_mul(24).ok_or_else(|| {
        VizError::InvalidData("VTU points byte size overflow".to_owned())
    })?;
    let conn_bytes =
        to_u64(mesh.connectivity.len())?
            .checked_mul(4)
            .ok_or_else(|| {
                VizError::InvalidData("VTU connectivity byte size overflow".to_owned())
            })?;
    let off_bytes = to_u64(mesh.offsets.len())?.checked_mul(4).ok_or_else(|| {
        VizError::InvalidData("VTU offsets byte size overflow".to_owned())
    })?;
    let types_bytes = to_u64(n_cells)?;
    let field_bytes = to_u64(n_cells)?.checked_mul(8).ok_or_else(|| {
        VizError::InvalidData("VTU field byte size overflow".to_owned())
    })?;

    let mut cur_offset = 0_u64;
    let advance = |off: &mut u64, payload: u64| -> Result<u64, VizError> {
        let start = *off;
        *off = start
            .checked_add(8)
            .and_then(|v| v.checked_add(payload))
            .ok_or_else(|| {
                VizError::InvalidData("VTU appended offset overflow".to_owned())
            })?;
        Ok(start)
    };
    let off_pts = advance(&mut cur_offset, pts_bytes)?;
    let off_conn = advance(&mut cur_offset, conn_bytes)?;
    let off_offs = advance(&mut cur_offset, off_bytes)?;
    let off_types = advance(&mut cur_offset, types_bytes)?;
    let mut field_offsets = Vec::with_capacity(fields.len());
    for _ in fields {
        field_offsets.push(advance(&mut cur_offset, field_bytes)?);
    }

    writeln!(w, "<?xml version=\"1.0\"?>")?;
    writeln!(
        w,
        "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"
    )?;
    writeln!(w, "  <UnstructuredGrid>")?;
    writeln!(
        w,
        "    <Piece NumberOfPoints=\"{n_points}\" NumberOfCells=\"{n_cells}\">"
    )?;
    writeln!(w, "      <Points>")?;
    writeln!(
        w,
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{off_pts}\"/>"
    )?;
    writeln!(w, "      </Points>")?;
    writeln!(w, "      <Cells>")?;
    writeln!(
        w,
        "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"appended\" offset=\"{off_conn}\"/>"
    )?;
    writeln!(
        w,
        "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"appended\" offset=\"{off_offs}\"/>"
    )?;
    writeln!(
        w,
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\"{off_types}\"/>"
    )?;
    writeln!(w, "      </Cells>")?;
    writeln!(w, "      <CellData>")?;
    for (field, &foff) in fields.iter().zip(&field_offsets) {
        let escaped = xml_escape(field.name);
        writeln!(
            w,
            "        <DataArray type=\"Float64\" Name=\"{escaped}\" format=\"appended\" offset=\"{foff}\"/>"
        )?;
    }
    writeln!(w, "      </CellData>")?;
    writeln!(w, "    </Piece>")?;
    writeln!(w, "  </UnstructuredGrid>")?;
    write!(w, "  <AppendedData encoding=\"raw\">\n   _")?;
    write_vtu_binary_payload(
        &mut w,
        mesh,
        fields,
        (pts_bytes, conn_bytes, off_bytes, types_bytes, field_bytes),
    )?;
    writeln!(w, "\n  </AppendedData>")?;
    writeln!(w, "</VTKFile>")?;
    w.flush()?;
    Ok(())
}

/// Incremental `.pvd` `ParaView` Data collection writer emitting one `.vtu` file per timestep.
pub struct PvdSeriesWriter {
    out_dir: PathBuf,
    series_name: String,
    entries: Vec<(f64, String)>,
}

impl PvdSeriesWriter {
    /// Initialize a `.pvd` collection writer targeting `out_dir/{series_name}.pvd`.
    ///
    /// # Errors
    /// Returns `VizError::InvalidData` if `series_name` contains path separators or invalid XML chars,
    /// or `VizError::Io` if `out_dir` cannot be created.
    pub fn new(
        out_dir: impl AsRef<Path>,
        series_name: impl Into<String>,
    ) -> Result<Self, VizError> {
        let out_dir = out_dir.as_ref().to_path_buf();
        let series_name = series_name.into();
        if series_name.trim().is_empty()
            || series_name == "."
            || series_name.contains('/')
            || series_name.contains('\\')
            || series_name.contains('\0')
            || series_name.contains("..")
            || series_name.chars().any(|c| !is_legal_xml_char(c))
        {
            return Err(VizError::InvalidData(format!(
                "invalid PVD series_name '{series_name}'"
            )));
        }
        fs::create_dir_all(&out_dir)?;
        Ok(Self {
            out_dir,
            series_name,
            entries: Vec::new(),
        })
    }

    /// Write `step_{idx:04}.vtu` and refresh `{series_name}.pvd`.
    ///
    /// # Errors
    /// Returns `VizError::InvalidData` for non-finite `timestep` or invalid mesh/fields, or
    /// `VizError::Io` on write failure.
    pub fn push_step(
        &mut self,
        timestep: f64,
        mesh: &UnstructuredMeshView<'_>,
        fields: &[CellFieldView<'_>],
    ) -> Result<PathBuf, VizError> {
        if !timestep.is_finite() {
            return Err(VizError::InvalidData(format!(
                "non-finite PVD timestep {timestep}"
            )));
        }
        let idx = self.entries.len();
        let filename = format!("step_{idx:04}.vtu");
        let vtu_path = self.out_dir.join(&filename);
        write_vtu(&vtu_path, mesh, fields)?;
        self.entries.push((timestep, filename));
        self.write_pvd_manifest()?;
        Ok(vtu_path)
    }

    /// Path to the `.pvd` collection manifest file.
    #[must_use]
    pub fn pvd_path(&self) -> PathBuf {
        self.out_dir.join(format!("{}.pvd", self.series_name))
    }

    /// Rewrites `{series_name}.pvd` with all recorded steps so partial runs remain readable.
    fn write_pvd_manifest(&self) -> Result<(), VizError> {
        let mut w = BufWriter::new(File::create(self.pvd_path())?);
        writeln!(w, "<?xml version=\"1.0\"?>")?;
        writeln!(
            w,
            "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">"
        )?;
        writeln!(w, "  <Collection>")?;
        for (t, file) in &self.entries {
            let escaped = xml_escape(file);
            writeln!(
                w,
                "    <DataSet timestep=\"{t:.12e}\" group=\"\" part=\"0\" file=\"{escaped}\"/>"
            )?;
        }
        writeln!(w, "  </Collection>")?;
        writeln!(w, "</VTKFile>")?;
        w.flush()?;
        Ok(())
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtk_pvd_wedge_series_roundtrip() {
        let dir = crate::unique_temp_dir("vtk_pvd");
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [0.0, 0.0, 10.0],
            [1.0, 0.0, 10.0],
            [0.5, 0.866, 10.0],
        ];
        let connectivity = [0_u32, 2, 1, 3, 5, 4];
        let offsets = [6_u32];
        let cell_types = [VtkCellType::Wedge];
        let mesh = UnstructuredMeshView {
            points: &points,
            connectivity: &connectivity,
            offsets: &offsets,
            cell_types: &cell_types,
        };

        let mut writer = PvdSeriesWriter::new(&dir, "sim").expect("init pvd");
        let t0 = [600.0];
        let t1 = [650.0];
        writer
            .push_step(
                0.0,
                &mesh,
                &[CellFieldView {
                    name: "t_na_k",
                    values: &t0,
                }],
            )
            .expect("step 0");
        writer
            .push_step(
                0.5,
                &mesh,
                &[CellFieldView {
                    name: "t_na_k",
                    values: &t1,
                }],
            )
            .expect("step 1");

        let vtu0 = fs::read_to_string(dir.join("step_0000.vtu")).expect("read step 0");
        let vtu1 = fs::read_to_string(dir.join("step_0001.vtu")).expect("read step 1");
        let pvd = fs::read_to_string(dir.join("sim.pvd")).expect("read sim.pvd");

        assert!(vtu0.contains("<UnstructuredGrid>") && vtu0.contains("<CellData>"));
        assert!(vtu0.contains("Name=\"t_na_k\"") && vtu0.contains("13"));
        assert!(vtu1.contains("6.500000000000e2") || vtu1.contains("6.500000000000e+02"));
        assert!(pvd.contains("<Collection>"));
        assert!(
            pvd.contains("file=\"step_0000.vtu\"")
                && pvd.contains("file=\"step_0001.vtu\"")
        );
        assert!(
            pvd.contains("timestep=\"5.000000000000e-1\"")
                || pvd.contains("timestep=\"5.000000000000e-01\"")
        );

        fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }

    #[test]
    fn vtk_rejects_nan_bad_arity_duplicate_field_and_path_traversal() {
        let dir = crate::unique_temp_dir("vtk_neg");
        assert!(PvdSeriesWriter::new(&dir, "../evil").is_err());

        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.866, 0.0]];
        let mesh = UnstructuredMeshView {
            points: &points,
            connectivity: &[0, 1, 2],
            offsets: &[3],
            cell_types: &[VtkCellType::Triangle],
        };
        let bad_vals = [f64::NAN];
        assert!(
            write_vtu(
                &dir.join("nan.vtu"),
                &mesh,
                &[CellFieldView {
                    name: "f",
                    values: &bad_vals
                }]
            )
            .is_err()
        );
        let ok_vals = [1.0];
        assert!(
            write_vtu(
                &dir.join("dup.vtu"),
                &mesh,
                &[
                    CellFieldView {
                        name: "f",
                        values: &ok_vals
                    },
                    CellFieldView {
                        name: "f",
                        values: &ok_vals
                    },
                ]
            )
            .is_err()
        );
        let bad_mesh = UnstructuredMeshView {
            points: &points,
            connectivity: &[0, 1, 2],
            offsets: &[3],
            cell_types: &[VtkCellType::Quad],
        };
        assert!(
            write_vtu(
                &dir.join("arity.vtu"),
                &bad_mesh,
                &[CellFieldView {
                    name: "f",
                    values: &ok_vals
                }]
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtk_binary_appended_vtu_writes_valid_offsets_and_payload() {
        let dir = crate::unique_temp_dir("vtk_bin");
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [0.0, 0.0, 10.0],
            [1.0, 0.0, 10.0],
            [0.5, 0.866, 10.0],
        ];
        let connectivity = [0_u32, 2, 1, 3, 5, 4];
        let offsets = [6_u32];
        let cell_types = [VtkCellType::Wedge];
        let mesh = UnstructuredMeshView {
            points: &points,
            connectivity: &connectivity,
            offsets: &offsets,
            cell_types: &cell_types,
        };
        let vals = [725.5_f64];
        let bin_path = dir.join("step_bin.vtu");
        write_vtu_binary(
            &bin_path,
            &mesh,
            &[CellFieldView {
                name: "t_na_k",
                values: &vals,
            }],
        )
        .expect("write binary vtu");
        let raw = fs::read(&bin_path).expect("read binary vtu");
        let header = String::from_utf8_lossy(&raw);
        assert!(header.contains("header_type=\"UInt64\""));
        assert!(header.contains("format=\"appended\" offset=\"0\""));
        assert!(header.contains("<AppendedData encoding=\"raw\">"));
        assert!(header.contains("</VTKFile>"));
        fs::remove_dir_all(&dir).expect("cleanup binary vtu dir");
    }
}
