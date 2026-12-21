// SPDX-License-Identifier: MIT

//! Nested-dissection multifrontal 2x2 block Cholesky `P A P^T = L L^T` for SPD `SP3` within-group
//! operators on meshes where a fill-reducing ordering clearly beats the envelope (wide `RZ`
//! grids such as the depletion workload, whose RCM envelope stores 2.4x more blocks and costs
//! 3.8x more factor work than this factor).
//!
//! - **Ordering**: recursive bisection by breadth-first level structures rooted at a George-Liu
//!   pseudo-peripheral node. The separator is the smallest level that crosses the median or lies in
//!   the central 40 % of the subdomain; parts are numbered before their separator, so the column
//!   order is a postorder of the dissection tree.
//! - **Supernodes**: every dissection-tree node (separator, or leaf of at most [`ND_LEAF_CELLS`]
//!   cells) is one dense supernode. Its front rows are its own columns followed by the ascending
//!   below-diagonal rows coupled to it through the matrix or its children.
//! - **Numeric factorization**: multifrontal. Each front is assembled from the matrix columns and
//!   the children's update matrices (extend-add), its leading columns are factored densely and its
//!   Schur complement goes to the parent. Independent subtrees run in parallel; every front's
//!   arithmetic order is fixed, so the factor is identical however subtrees are scheduled.
//! - **Solves**: dense per-supernode triangular sweeps with gathers/scatters of the below rows.
//!
//! The pattern-only analysis (ordering, tree, row structures, cost estimates and the
//! envelope-versus-ND decision) is cached per sparsity pattern, because depletion and transient
//! drivers re-factor the same pattern at every assembly. Its structural invariants are
//! machine-checked: the ordering is a bijection (Creusot `C15`), offset tables are exact prefix
//! sums (`C16`), and the tree is postordered with ascending below-diagonal rows (`C22`).

use crate::NeutronicsError;
use std::sync::{Arc, Mutex, OnceLock};

use atome_data::Bsr2x2MatrixF64;
use atome_kernel::cast::u32_to_usize;
use atome_kernel::csr::csr_row_range;
use atome_kernel::etree::{NO_PARENT, validate_postorder_forest, validate_rows_below};
use atome_kernel::perm::invert_permutation;
use atome_kernel::prefix::exclusive_prefix_sum;
use rayon::prelude::*;

use crate::envelope::{BlockEnvelopeCholesky, ENVELOPE_MAX_CELLS, envelope_estimate};

// - constants section                                                                - //

/// Largest dense leaf of the dissection tree (cells).
const ND_LEAF_CELLS: usize = 8;
/// Largest mesh (cells) for which the nested-dissection factor is considered.
const ND_MAX_CELLS: usize = 65_536;
/// Largest admissible dense front (cells): `(2 * 512)^2` doubles = 8 MiB of scratch.
const ND_MAX_FRONT_CELLS: usize = 512;
/// Largest admissible factor (2x2 blocks), i.e. 64 MiB of panels.
const ND_MAX_STORAGE_BLOCKS: usize = 2_000_000;
/// Subtree work (block multiply-adds) above which sibling subtrees are factored in parallel.
const ND_PAR_SUBTREE_MACS: usize = 150_000;
/// Subtree panel size (scalars) above which sibling subtrees are solved in parallel.
const ND_PAR_SOLVE_SCALARS: usize = 60_000;
/// Factor size (panel scalars) below which solves use the sequential in-place sweep.
const ND_SEQ_SOLVE_SCALARS: usize = 200_000;
/// Per-supernode solve overhead charged in the envelope-versus-ND decision (2x2 blocks): it
/// keeps narrow strips (e.g. the 20 x 80 `th` mesh, 23 % fewer blocks over 420 supernodes) on
/// the envelope, whose row kernel has no per-node cost.
const ND_SUPERNODE_OVERHEAD_BLOCKS: usize = 10;
/// Number of pattern analyses kept in the process-wide cache.
const SYMBOLIC_CACHE_LEN: usize = 4;
/// Panel width of the blocked dense partial Cholesky.
const PANEL_NB: usize = 8;

// - functions section                                                                - //

/// Wraps a message into a nested-dissection `NeutronicsError::InvalidInput`.
fn layout_err(msg: &str) -> NeutronicsError {
    NeutronicsError::InvalidInput(format!("nested-dissection Cholesky: {msg}"))
}

/// Off-diagonal cell adjacency `(ptr, nbrs)` of a (structurally symmetric) BSR pattern.
fn cell_adjacency(
    nc: usize,
    indptr: &[u32],
    indices: &[u32],
) -> (Vec<usize>, Vec<usize>) {
    let mut ptr = Vec::with_capacity(nc + 1);
    let mut nbrs = Vec::with_capacity(indices.len().saturating_sub(nc));
    ptr.push(0);
    for i in 0..nc {
        let (s, e) = csr_row_range(indptr, i);
        nbrs.extend(
            indices[s..e]
                .iter()
                .map(|&c| u32_to_usize(c))
                .filter(|&c| c != i),
        );
        ptr.push(nbrs.len());
    }
    (ptr, nbrs)
}

/// Level `k` in `1..levels - 1` used as separator: the smallest level among those crossing the
/// median or lying in the central 40 % of the subdomain (ties: the most balanced).
fn separator_level(offs: &[usize], n: usize) -> usize {
    let n_lev = offs.len() - 1;
    let mut best: Option<(usize, usize, usize)> = None;
    for k in 1..n_lev - 1 {
        let (before, through) = (offs[k], offs[k + 1]);
        let crosses_median = 2 * before < n && n <= 2 * through;
        let in_band = 10 * before >= 3 * n && 10 * through <= 7 * n;
        if !(crosses_median || in_band) {
            continue;
        }
        let key = (through - before, (2 * through).abs_diff(n), k);
        if best.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
            best = Some(key);
        }
    }
    best.map_or_else(|| (n_lev / 2).clamp(1, n_lev - 2), |b| b.2)
}

// - structures section                                                               - //

/// Recursive nested dissection state (membership / visit tags avoid per-call allocations).
struct Dissection<'g> {
    ptr: &'g [usize],
    nbrs: &'g [usize],
    member: Vec<u32>,
    seen: Vec<u32>,
    member_tag: u32,
    seen_tag: u32,
    order: Vec<usize>,
    sn_sizes: Vec<usize>,
    parent: Vec<usize>,
}

impl<'g> Dissection<'g> {
    // constructors
    /// Allocates empty visit/membership tag buffers for an `nc`-cell adjacency graph.
    fn new(nc: usize, ptr: &'g [usize], nbrs: &'g [usize]) -> Self {
        Self {
            ptr,
            nbrs,
            member: vec![0; nc],
            seen: vec![0; nc],
            member_tag: 0,
            seen_tag: 0,
            order: Vec::with_capacity(nc),
            sn_sizes: Vec::new(),
            parent: Vec::new(),
        }
    }

    // functions
    fn degree(&self, v: usize) -> usize {
        self.ptr[v + 1] - self.ptr[v]
    }

    /// Returns a fresh nonzero subdomain membership tag, clearing `member` on `u32` wrap.
    fn next_member_tag(&mut self) -> u32 {
        if self.member_tag == u32::MAX {
            self.member.fill(0);
            self.member_tag = 0;
        }
        self.member_tag += 1;
        self.member_tag
    }

    /// Returns a fresh nonzero BFS visit tag, clearing `seen` on `u32` wrap.
    fn next_seen_tag(&mut self) -> u32 {
        if self.seen_tag == u32::MAX {
            self.seen.fill(0);
            self.seen_tag = 0;
        }
        self.seen_tag += 1;
        self.seen_tag
    }

    /// Appends `cells` as one supernode (columns numbered in emission order).
    fn emit(&mut self, cells: &[usize]) -> usize {
        self.order.extend_from_slice(cells);
        self.sn_sizes.push(cells.len());
        self.parent.push(NO_PARENT);
        self.parent.len() - 1
    }

    /// Breadth-first level structure of the member set `tag` from `root`: visiting order and level
    /// offsets (`levels = offs.len() - 1`).
    fn bfs(&mut self, root: usize, tag: u32) -> (Vec<usize>, Vec<usize>) {
        let (ptr, nbrs) = (self.ptr, self.nbrs);
        let stag = self.next_seen_tag();
        let mut nodes = vec![root];
        self.seen[root] = stag;
        let mut offs = vec![0, 1];
        loop {
            let (lo, hi) = (offs[offs.len() - 2], offs[offs.len() - 1]);
            for idx in lo..hi {
                let v = nodes[idx];
                for &w in &nbrs[ptr[v]..ptr[v + 1]] {
                    if self.member[w] == tag && self.seen[w] != stag {
                        self.seen[w] = stag;
                        nodes.push(w);
                    }
                }
            }
            if nodes.len() == hi {
                return (nodes, offs);
            }
            offs.push(nodes.len());
        }
    }

    /// Connected components of the member set `tag` restricted to `nodes`.
    fn components(&mut self, nodes: &[usize], tag: u32) -> Vec<Vec<usize>> {
        let (ptr, nbrs) = (self.ptr, self.nbrs);
        let stag = self.next_seen_tag();
        let mut comps = Vec::new();
        for &s in nodes {
            if self.seen[s] == stag {
                continue;
            }
            self.seen[s] = stag;
            let mut comp = vec![s];
            let mut head = 0;
            while let Some(&v) = comp.get(head) {
                head += 1;
                for &w in &nbrs[ptr[v]..ptr[v + 1]] {
                    if self.member[w] == tag && self.seen[w] != stag {
                        self.seen[w] = stag;
                        comp.push(w);
                    }
                }
            }
            comps.push(comp);
        }
        comps
    }

    /// George-Liu pseudo-peripheral node of the member set `tag`, starting from `seed`.
    fn pseudo_peripheral(&mut self, seed: usize, tag: u32) -> usize {
        let mut root = seed;
        let mut ecc = 0_usize;
        for _ in 0..8 {
            let (nodes, offs) = self.bfs(root, tag);
            let depth = offs.len() - 2;
            let cand = nodes[offs[offs.len() - 2]..]
                .iter()
                .copied()
                .min_by_key(|&v| (self.degree(v), v))
                .unwrap_or(root);
            if ecc > 0 && depth <= ecc {
                break;
            }
            ecc = depth;
            if cand == root {
                break;
            }
            root = cand;
        }
        root
    }

    /// Dissects a possibly disconnected subdomain; returns the top supernode of each component.
    fn dissect(&mut self, nodes: &[usize]) -> Vec<usize> {
        let tag = self.next_member_tag();
        for &v in nodes {
            self.member[v] = tag;
        }
        let comps = self.components(nodes, tag);
        comps
            .into_iter()
            .map(|c| self.dissect_connected(&c))
            .collect()
    }

    /// Dissects a connected subdomain; returns its top supernode.
    fn dissect_connected(&mut self, nodes: &[usize]) -> usize {
        if nodes.len() <= ND_LEAF_CELLS {
            return self.emit(nodes);
        }
        let tag = self.next_member_tag();
        for &v in nodes {
            self.member[v] = tag;
        }
        let Some(seed) = nodes.iter().copied().min_by_key(|&v| (self.degree(v), v))
        else {
            return self.emit(nodes);
        };
        let root = self.pseudo_peripheral(seed, tag);
        let (bfs_nodes, offs) = self.bfs(root, tag);
        if offs.len() - 1 < 3 {
            return self.emit(&bfs_nodes);
        }
        let k = separator_level(&offs, nodes.len());
        let sep = bfs_nodes[offs[k]..offs[k + 1]].to_vec();
        let mut rest = Vec::with_capacity(nodes.len() - sep.len());
        rest.extend_from_slice(&bfs_nodes[..offs[k]]);
        rest.extend_from_slice(&bfs_nodes[offs[k + 1]..]);
        let tops = self.dissect(&rest);
        let id = self.emit(&sep);
        for t in tops {
            self.parent[t] = id;
        }
        id
    }
}

// - functions section                                                                - //

/// Children lists `(child_ptr, children)` of a postordered forest, children in increasing order.
fn children_lists(parent: &[usize]) -> Result<(Vec<usize>, Vec<usize>), NeutronicsError> {
    let n = parent.len();
    let mut counts = vec![0_usize; n];
    for &p in parent {
        if p != NO_PARENT {
            counts[p] += 1;
        }
    }
    let child_ptr = exclusive_prefix_sum(&counts)?;
    let mut fill = child_ptr.clone();
    let mut children = vec![0_usize; child_ptr[n]];
    for (s, &p) in parent.iter().enumerate() {
        if p != NO_PARENT {
            children[fill[p]] = s;
            fill[p] += 1;
        }
    }
    Ok((child_ptr, children))
}

/// First supernode of every subtree, checking that each subtree occupies the contiguous range
/// `subtree_first[s]..=s` (children subtrees in order, then `s`) and that roots tile `0..n`.
fn subtree_starts(
    parent: &[usize],
    child_ptr: &[usize],
    children: &[usize],
) -> Result<Vec<usize>, NeutronicsError> {
    let n = parent.len();
    let mut first = vec![0_usize; n];
    for s in 0..n {
        let kids = &children[child_ptr[s]..child_ptr[s + 1]];
        first[s] = kids.first().map_or(s, |&c| first[c]);
        let mut expect = first[s];
        for &c in kids {
            if first[c] != expect {
                return Err(layout_err("subtree is not contiguous in postorder"));
            }
            expect = c + 1;
        }
        if expect != s {
            return Err(layout_err("subtree is not contiguous in postorder"));
        }
    }
    let mut expect = 0_usize;
    for (s, &p) in parent.iter().enumerate() {
        if p == NO_PARENT {
            if first[s] != expect {
                return Err(layout_err("root subtrees do not tile the supernodes"));
            }
            expect = s + 1;
        }
    }
    if expect != n {
        return Err(layout_err("root subtrees do not tile the supernodes"));
    }
    if !atome_kernel::etree::validate_postorder_subtrees(parent, &first) {
        return Err(layout_err(
            "elimination forest failed C22 contiguous postorder validation",
        ));
    }
    Ok(first)
}

/// Below-diagonal row structure of every supernode (new numbering, ascending): rows coupled to
/// its columns through the matrix, plus its children's rows past its last column.
fn below_rows(
    graph: (&[usize], &[usize]),
    perm: &[usize],
    inv: &[usize],
    sn_start: &[usize],
    tree: (&[usize], &[usize]),
) -> Result<(Vec<usize>, Vec<u32>), NeutronicsError> {
    let (adj_ptr, adj) = graph;
    let (child_ptr, children) = tree;
    let n_sn = sn_start.len() - 1;
    let mut mark = vec![usize::MAX; perm.len()];
    let mut row_ptr = Vec::with_capacity(n_sn + 1);
    let mut rows: Vec<u32> = Vec::new();
    let mut buf: Vec<usize> = Vec::new();
    row_ptr.push(0);
    for s in 0..n_sn {
        let (a, b) = (sn_start[s], sn_start[s + 1]);
        buf.clear();
        for &old in &perm[a..b] {
            for &w in &adj[adj_ptr[old]..adj_ptr[old + 1]] {
                let r = inv[w];
                if r >= b && mark[r] != s {
                    mark[r] = s;
                    buf.push(r);
                }
            }
        }
        for &t in &children[child_ptr[s]..child_ptr[s + 1]] {
            for &r32 in &rows[row_ptr[t]..row_ptr[t + 1]] {
                let r = u32_to_usize(r32);
                if r >= b && mark[r] != s {
                    mark[r] = s;
                    buf.push(r);
                }
            }
        }
        buf.sort_unstable();
        for &r in &buf {
            rows.push(u32::try_from(r).map_err(|_| layout_err("row index exceeds u32"))?);
        }
        row_ptr.push(rows.len());
    }
    Ok((row_ptr, rows))
}

/// Position (cell index inside the parent's front) of every below-diagonal row, aligned with
/// `rows`: rows inside the parent's columns map to `r - start(parent)`, the others follow the
/// parent's own columns in its ascending row list.
fn parent_positions(
    sn_start: &[usize],
    parent: &[usize],
    row_ptr: &[usize],
    rows: &[u32],
) -> Result<Vec<u32>, NeutronicsError> {
    let mut pos = vec![0_u32; rows.len()];
    for (t, &p) in parent.iter().enumerate() {
        let (lo, hi) = (row_ptr[t], row_ptr[t + 1]);
        if lo == hi {
            continue;
        }
        if p == NO_PARENT {
            return Err(layout_err("root supernode with below-diagonal rows"));
        }
        let (a, b) = (sn_start[p], sn_start[p + 1]);
        let prow = &rows[row_ptr[p]..row_ptr[p + 1]];
        for (slot, &r32) in pos[lo..hi].iter_mut().zip(&rows[lo..hi]) {
            let q = front_position(u32_to_usize(r32), a, b, prow)
                .ok_or_else(|| layout_err("child row outside its parent front"))?;
            *slot =
                u32::try_from(q).map_err(|_| layout_err("front position exceeds u32"))?;
        }
    }
    Ok(pos)
}

// - structures section                                                               - //

/// Per-supernode cost bookkeeping of the analysis.
struct Costs {
    panel_ptr: Vec<usize>,
    front_ptr: Vec<usize>,
    work: Vec<usize>,
    lower_blocks: usize,
    storage_blocks: usize,
    factor_macs: usize,
    max_front: usize,
}

impl Costs {
    // functions
    /// Computes panel/front scalar offsets, block counts, and subtree MAC work in postorder.
    fn compute(
        sn_start: &[usize],
        row_ptr: &[usize],
        tree: (&[usize], &[usize]),
    ) -> Result<Self, NeutronicsError> {
        let (child_ptr, children) = tree;
        let n_sn = sn_start.len() - 1;
        let mut panel_sizes = Vec::with_capacity(n_sn);
        let mut front_sizes = Vec::with_capacity(n_sn);
        let mut work = vec![0_usize; n_sn];
        let (mut lower_blocks, mut storage_blocks, mut factor_macs) =
            (0_usize, 0_usize, 0_usize);
        let mut max_front = 0_usize;
        for s in 0..n_sn {
            let k = sn_start[s + 1] - sn_start[s];
            let b = row_ptr[s + 1] - row_ptr[s];
            panel_sizes.push(4 * k * (k + b));
            front_sizes.push(2 * (k + b));
            lower_blocks += k * (k - 1) / 2 + k * b;
            storage_blocks += k * (k + b);
            let macs = k * k * k / 6 + k * k * b / 2 + k * b * (b + 1) / 2;
            factor_macs += macs;
            let kids_work: usize = children[child_ptr[s]..child_ptr[s + 1]]
                .iter()
                .map(|&c| work[c])
                .sum();
            work[s] = macs + kids_work;
            max_front = max_front.max(k + b);
        }
        Ok(Self {
            panel_ptr: exclusive_prefix_sum(&panel_sizes)?,
            front_ptr: exclusive_prefix_sum(&front_sizes)?,
            work,
            lower_blocks,
            storage_blocks,
            factor_macs,
            max_front,
        })
    }
}

/// Pattern-only analysis of the nested-dissection factor (cached per sparsity pattern).
#[derive(Debug)]
pub(crate) struct NdSymbolic {
    nc: usize,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    /// Whether the ND factor is admissible and predicted clearly cheaper than the envelope.
    prefer_nd: bool,
    /// `perm[new] = old` cell index.
    perm: Vec<usize>,
    /// `inv[old] = new` cell index.
    inv: Vec<usize>,
    /// Supernode column ranges `sn_start[s]..sn_start[s + 1]` (new numbering).
    sn_start: Vec<usize>,
    sn_parent: Vec<usize>,
    child_ptr: Vec<usize>,
    children: Vec<usize>,
    subtree_first: Vec<usize>,
    /// Subtree work (block multiply-adds) used for parallel scheduling decisions.
    work: Vec<usize>,
    row_ptr: Vec<usize>,
    rows: Vec<u32>,
    /// Scalar offsets of the supernode panels (column-major, `2k` columns of `2(k + b)` rows).
    panel_ptr: Vec<usize>,
    /// Scalar offsets of the per-supernode solve work vectors (`2(k + b)` each).
    front_ptr: Vec<usize>,
    /// Cell position of every below-diagonal row inside its parent's front (aligned with `rows`).
    rows_pos: Vec<u32>,
    storage_blocks: usize,
    factor_macs: usize,
}

impl NdSymbolic {
    // functions
    /// Runs nested-dissection ordering, builds the supernode elimination forest, validates `C22`
    /// invariants, and decides whether `ND` beats the RCM envelope factor.
    fn analyze(mat: &Bsr2x2MatrixF64) -> Result<Self, NeutronicsError> {
        let nc = u32_to_usize(mat.n_cells);
        let (adj_ptr, adj) = cell_adjacency(nc, &mat.indptr, &mat.indices);
        let mut dis = Dissection::new(nc, &adj_ptr, &adj);
        let all: Vec<usize> = (0..nc).collect();
        let _roots = dis.dissect(&all);
        let Dissection {
            order: perm,
            sn_sizes,
            parent: sn_parent,
            ..
        } = dis;
        if perm.len() != nc || sn_sizes.contains(&0) {
            return Err(layout_err(
                "dissection did not number every cell exactly once",
            ));
        }
        let inv = invert_permutation(&perm)?;
        let sn_start = exclusive_prefix_sum(&sn_sizes)?;
        if !validate_postorder_forest(&sn_parent) {
            return Err(layout_err("dissection tree is not postordered (C22)"));
        }
        let (child_ptr, children) = children_lists(&sn_parent)?;
        let subtree_first = subtree_starts(&sn_parent, &child_ptr, &children)?;
        let (row_ptr, rows) = below_rows(
            (&adj_ptr, &adj),
            &perm,
            &inv,
            &sn_start,
            (&child_ptr, &children),
        )?;
        if !validate_rows_below(nc, &sn_start[1..], &row_ptr, &rows) {
            return Err(layout_err("below-diagonal row structure is invalid (C22)"));
        }
        let costs = Costs::compute(&sn_start, &row_ptr, (&child_ptr, &children))?;
        let rows_pos = parent_positions(&sn_start, &sn_parent, &row_ptr, &rows)?;
        // C22 again: each child's front positions strictly ascend (and stay inside the largest
        // front), so extend-add and the solves keep lower-triangle entries in the lower triangle.
        let zero_ends = vec![0_usize; sn_parent.len()];
        if !validate_rows_below(costs.max_front, &zero_ends, &row_ptr, &rows_pos) {
            return Err(layout_err("child front positions are not ascending (C22)"));
        }
        let nd_ok = nc <= ND_MAX_CELLS
            && costs.max_front <= ND_MAX_FRONT_CELLS
            && costs.storage_blocks <= ND_MAX_STORAGE_BLOCKS;
        let prefer_nd = nd_ok && {
            if nc <= ENVELOPE_MAX_CELLS {
                let (env, env_macs, env_ok) =
                    envelope_estimate(nc, &mat.indptr, &mat.indices)?;
                let nd_cost =
                    costs.lower_blocks + ND_SUPERNODE_OVERHEAD_BLOCKS * sn_parent.len();
                !env_ok || (nd_cost * 10 <= env * 8 && costs.factor_macs <= env_macs)
            } else {
                true
            }
        };
        Ok(Self {
            nc,
            indptr: mat.indptr.clone(),
            indices: mat.indices.clone(),
            prefer_nd,
            perm,
            inv,
            sn_start,
            sn_parent,
            child_ptr,
            children,
            subtree_first,
            work: costs.work,
            row_ptr,
            rows,
            panel_ptr: costs.panel_ptr,
            front_ptr: costs.front_ptr,
            rows_pos,
            storage_blocks: costs.storage_blocks,
            factor_macs: costs.factor_macs,
        })
    }

    fn matches(&self, mat: &Bsr2x2MatrixF64) -> bool {
        self.nc == u32_to_usize(mat.n_cells)
            && self.indptr == mat.indptr
            && self.indices == mat.indices
    }

    fn n_supernodes(&self) -> usize {
        self.sn_parent.len()
    }

    fn children_of(&self, s: usize) -> &[usize] {
        &self.children[self.child_ptr[s]..self.child_ptr[s + 1]]
    }

    fn rows_of(&self, s: usize) -> &[u32] {
        &self.rows[self.row_ptr[s]..self.row_ptr[s + 1]]
    }

    fn rows_pos_of(&self, s: usize) -> &[u32] {
        &self.rows_pos[self.row_ptr[s]..self.row_ptr[s + 1]]
    }

    /// Scalars of the panels in the subtree rooted at `s` (its parallel-solve work estimate).
    fn subtree_panel_scalars(&self, s: usize) -> usize {
        self.panel_ptr[s + 1] - self.panel_ptr[self.subtree_first[s]]
    }
}

// - functions section                                                                - //

/// Process-wide MRU cache of up to [`SYMBOLIC_CACHE_LEN`] pattern analyses.
fn symbolic_cache() -> &'static Mutex<Vec<Arc<NdSymbolic>>> {
    static CACHE: OnceLock<Mutex<Vec<Arc<NdSymbolic>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Pattern analysis for `mat`, reused from the process-wide cache on an exact pattern match.
fn symbolic_for(mat: &Bsr2x2MatrixF64) -> Result<Arc<NdSymbolic>, NeutronicsError> {
    if let Ok(cache) = symbolic_cache().lock()
        && let Some(hit) = cache.iter().find(|s| s.matches(mat))
    {
        return Ok(Arc::clone(hit));
    }
    let sym = Arc::new(NdSymbolic::analyze(mat)?);
    if let Ok(mut cache) = symbolic_cache().lock() {
        cache.insert(0, Arc::clone(&sym));
        cache.truncate(SYMBOLIC_CACHE_LEN);
    }
    Ok(sym)
}

/// Position of new-numbered cell `cell` in the front of supernode columns `a..b` with below rows
/// `rows`.
fn front_position(cell: usize, a: usize, b: usize, rows: &[u32]) -> Option<usize> {
    if (a..b).contains(&cell) {
        return Some(cell - a);
    }
    let c32 = u32::try_from(cell).ok()?;
    rows.binary_search(&c32).ok().map(|i| b - a + i)
}

// - structures section                                                               - //

/// A supernode's front split in place: the leading `kk` columns live in its panel `p`
/// (column-major, leading dimension `m`), the trailing `mu = m - kk` columns in the update
/// buffer `u` (column-major, leading dimension `mu`, row offset `kk`). Only the lower triangle
/// is referenced.
struct SplitFront<'f> {
    p: &'f mut [f64],
    u: &'f mut [f64],
    m: usize,
    kk: usize,
}

impl SplitFront<'_> {
    // functions
    /// Adds `v` to front entry `(r, c)`, `r >= c`.
    #[inline]
    fn add(&mut self, r: usize, c: usize, v: f64) {
        if c < self.kk {
            self.p[c * self.m + r] += v;
        } else {
            let mu = self.m - self.kk;
            self.u[(c - self.kk) * mu + (r - self.kk)] += v;
        }
    }
}

// - functions section                                                                - //

/// Adds the matrix columns `a..b` (lower triangle, new numbering) into the front's panel.
fn assemble_matrix_columns(
    sym: &NdSymbolic,
    mat: &Bsr2x2MatrixF64,
    (a, b): (usize, usize),
    rows: &[u32],
    front: &mut SplitFront<'_>,
) -> Result<(), NeutronicsError> {
    for c in a..b {
        let c0 = 2 * (c - a);
        let (rs, re) = csr_row_range(&mat.indptr, sym.perm[c]);
        for (&oc, blk) in mat.indices[rs..re].iter().zip(&mat.blocks[rs..re]) {
            let r = sym.inv[u32_to_usize(oc)];
            if r < c {
                continue;
            }
            let r0 = 2 * front_position(r, a, b, rows)
                .ok_or_else(|| layout_err("matrix entry outside its front"))?;
            if r == c {
                front.add(c0, c0, blk[0]);
                front.add(c0 + 1, c0, blk[2]);
                front.add(c0 + 1, c0 + 1, blk[3]);
            } else {
                // Lower block `A_rc = A_cr^T` from row `c`'s block `A_cr` (symmetric matrix).
                front.add(r0, c0, blk[0]);
                front.add(r0 + 1, c0, blk[1]);
                front.add(r0, c0 + 1, blk[2]);
                front.add(r0 + 1, c0 + 1, blk[3]);
            }
        }
    }
    Ok(())
}

/// Extend-add of a child's update matrix (column-major, lower) into the parent front, the child's
/// row `i` landing on front cell `map[i]` (monotone, so lower stays lower).
fn extend_add(front: &mut SplitFront<'_>, upd: &[f64], map: &[u32]) {
    let mu = 2 * map.len();
    for (jc, &pj32) in map.iter().enumerate() {
        let pj = u32_to_usize(pj32);
        for jj in 0..2 {
            let j = 2 * jc + jj;
            let col = &upd[j * mu..(j + 1) * mu];
            let fj = 2 * pj + jj;
            if jj == 0 {
                front.add(2 * pj, fj, col[j]);
                front.add(2 * pj + 1, fj, col[j + 1]);
            } else {
                front.add(2 * pj + 1, fj, col[j]);
            }
            for (ic, &pi32) in map.iter().enumerate().skip(jc + 1) {
                let pi = u32_to_usize(pi32);
                front.add(2 * pi, fj, col[2 * ic]);
                front.add(2 * pi + 1, fj, col[2 * ic + 1]);
            }
        }
    }
}

/// Unblocked Cholesky of panel columns `j0..j0 + jb` (rows down to `m`), updating only the panel.
fn factor_panel(f: &mut [f64], m: usize, j0: usize, jb: usize) -> bool {
    for j in j0..j0 + jb {
        let d = f[j * m + j];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        let l = d.sqrt();
        f[j * m + j] = l;
        let inv = 1.0 / l;
        for v in &mut f[j * m + j + 1..(j + 1) * m] {
            *v *= inv;
        }
        let (left, right) = f.split_at_mut((j + 1) * m);
        let colj = &left[j * m..];
        for jj in j + 1..j0 + jb {
            let a = colj[jj];
            let dst = &mut right[(jj - j - 1) * m + jj..(jj - j) * m];
            for (d, &s) in dst.iter_mut().zip(&colj[jj..]) {
                *d -= a * s;
            }
        }
    }
    true
}

/// `dst -= sum_p srcs[p] * w[p]` over equal-length slices (rank-`PANEL_NB` column update).
#[inline]
fn rank_nb_update(dst: &mut [f64], srcs: [&[f64]; PANEL_NB], w: [f64; PANEL_NB]) {
    let [s0, s1, s2, s3, s4, s5, s6, s7] = srcs;
    for ((((((((d, &a0), &a1), &a2), &a3), &a4), &a5), &a6), &a7) in dst
        .iter_mut()
        .zip(s0)
        .zip(s1)
        .zip(s2)
        .zip(s3)
        .zip(s4)
        .zip(s5)
        .zip(s6)
        .zip(s7)
    {
        *d -= ((a0 * w[0] + a1 * w[1]) + (a2 * w[2] + a3 * w[3]))
            + ((a4 * w[4] + a5 * w[5]) + (a6 * w[6] + a7 * w[7]));
    }
}

/// Updates one trailing column `c` (rows `c..m`, stored in `dst`) by panel `j0..j0 + jb`.
#[inline]
fn update_column(dst: &mut [f64], pan: &[f64], m: usize, c: usize, jb: usize) {
    if jb == PANEL_NB {
        let w: [f64; PANEL_NB] = std::array::from_fn(|p| pan[p * m + c]);
        let srcs: [&[f64]; PANEL_NB] =
            std::array::from_fn(|p| &pan[p * m + c..(p + 1) * m]);
        rank_nb_update(dst, srcs, w);
    } else {
        for p in 0..jb {
            let wp = pan[p * m + c];
            for (d, &sv) in dst.iter_mut().zip(&pan[p * m + c..(p + 1) * m]) {
                *d -= wp * sv;
            }
        }
    }
}

/// Blocked right-looking partial Cholesky of the leading `kk` columns of a split front. On
/// success the panel holds `L` and the update buffer the Schur complement; `false` on a non-SPD
/// pivot.
fn partial_cholesky(front: &mut SplitFront<'_>) -> bool {
    let (m, kk) = (front.m, front.kk);
    let mu = m - kk;
    let mut j0 = 0;
    while j0 < kk {
        let jb = PANEL_NB.min(kk - j0);
        if !factor_panel(front.p, m, j0, jb) {
            return false;
        }
        let c0 = j0 + jb;
        let (panel, rest) = front.p.split_at_mut(c0 * m);
        let pan = &panel[j0 * m..];
        for c in c0..kk {
            update_column(&mut rest[(c - c0) * m + c..(c - c0 + 1) * m], pan, m, c, jb);
        }
        for c in kk..m {
            let uc = c - kk;
            update_column(&mut front.u[uc * mu + uc..(uc + 1) * mu], pan, m, c, jb);
        }
        j0 += jb;
    }
    true
}

// - types section                                                                    - //

/// Splits the contiguous panels of the subtrees rooted at `tops` (increasing) off the front of
/// `panels`, returning their slices and the remainder.
type SubtreeSplit<'p> = (Vec<&'p mut [f64]>, &'p mut [f64]);

// - functions section                                                                - //

/// Splits the contiguous postorder panel slices for the subtrees rooted at `tops`.
fn split_subtrees<'p>(
    sym: &NdSymbolic,
    tops: &[usize],
    panels: &'p mut [f64],
) -> Result<SubtreeSplit<'p>, NeutronicsError> {
    split_by(&sym.panel_ptr, &sym.subtree_first, tops, panels)
}

/// Splits per-supernode buffers laid out in postorder by the offset table `ptr`: the subtrees
/// rooted at `tops` (increasing, contiguous) come off the front, the remainder is returned.
fn split_by<'p>(
    ptr: &[usize],
    subtree_first: &[usize],
    tops: &[usize],
    buf: &'p mut [f64],
) -> Result<SubtreeSplit<'p>, NeutronicsError> {
    let mut rest = buf;
    let mut out = Vec::with_capacity(tops.len());
    for &t in tops {
        let len = ptr[t + 1] - ptr[subtree_first[t]];
        let (head, tail) = std::mem::take(&mut rest)
            .split_at_mut_checked(len)
            .ok_or_else(|| layout_err("subtree panels exceed the factor buffer"))?;
        out.push(head);
        rest = tail;
    }
    Ok((out, rest))
}

/// Assembles and factors supernode `s`'s front in place (panel `own`, fresh update buffer);
/// returns its update matrix for the parent (`None` on a non-SPD pivot).
fn factor_front(
    sym: &NdSymbolic,
    mat: &Bsr2x2MatrixF64,
    s: usize,
    updates: &[Vec<f64>],
    own: &mut [f64],
) -> Result<Option<Vec<f64>>, NeutronicsError> {
    let (a, b) = (sym.sn_start[s], sym.sn_start[s + 1]);
    let rows = sym.rows_of(s);
    let kk = 2 * (b - a);
    let m = kk + 2 * rows.len();
    if own.len() != kk * m {
        return Err(layout_err("panel size does not match its front"));
    }
    let mu = m - kk;
    let mut upd = vec![0.0_f64; mu * mu];
    let mut front = SplitFront {
        p: own,
        u: &mut upd,
        m,
        kk,
    };
    assemble_matrix_columns(sym, mat, (a, b), rows, &mut front)?;
    for (&t, child) in sym.children_of(s).iter().zip(updates) {
        extend_add(&mut front, child, sym.rows_pos_of(t));
    }
    if !partial_cholesky(&mut front) {
        return Ok(None);
    }
    Ok(Some(upd))
}

/// Factors the subtree rooted at `s` into `panels` (its contiguous panel range) and returns the
/// root's update matrix (`None` on a non-SPD pivot anywhere in the subtree).
fn factor_subtree(
    sym: &NdSymbolic,
    mat: &Bsr2x2MatrixF64,
    s: usize,
    panels: &mut [f64],
) -> Result<Option<Vec<f64>>, NeutronicsError> {
    let kids = sym.children_of(s);
    let (kid_panels, own) = split_subtrees(sym, kids, panels)?;
    let results: Vec<Option<Vec<f64>>> =
        if kids.len() > 1 && sym.work[s] >= ND_PAR_SUBTREE_MACS {
            kids.par_iter()
                .zip(kid_panels.into_par_iter())
                .map(|(&c, sl)| factor_subtree(sym, mat, c, sl))
                .collect::<Result<_, _>>()?
        } else {
            kids.iter()
                .zip(kid_panels)
                .map(|(&c, sl)| factor_subtree(sym, mat, c, sl))
                .collect::<Result<_, _>>()?
        };
    let Some(updates) = results.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    factor_front(sym, mat, s, &updates, own)
}

/// Splits the permuted vector range of a subtree into its children's column ranges (in order)
/// and the supernode's own columns.
fn split_columns<'y>(
    sym: &NdSymbolic,
    tops: &[usize],
    y: &'y mut [f64],
) -> (Vec<&'y mut [f64]>, &'y mut [f64]) {
    let mut rest = y;
    let mut out = Vec::with_capacity(tops.len());
    for &t in tops {
        let cut = (2 * (sym.sn_start[t + 1] - sym.sn_start[sym.subtree_first[t]]))
            .min(rest.len());
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(cut);
        out.push(head);
        rest = tail;
    }
    (out, rest)
}

/// Two dot products `(a . x, b . x)` sharing the loads of `x` (equal-length slices).
#[inline]
fn dot2(a: &[f64], b: &[f64], x: &[f64]) -> (f64, f64) {
    let (ac, ar) = a.as_chunks::<2>();
    let (bc, br) = b.as_chunks::<2>();
    let (xc, xr) = x.as_chunks::<2>();
    let (mut sa, mut sb) = ([0.0_f64; 2], [0.0_f64; 2]);
    for ((p, q), v) in ac.iter().zip(bc).zip(xc) {
        sa[0] += p[0] * v[0];
        sa[1] += p[1] * v[1];
        sb[0] += q[0] * v[0];
        sb[1] += q[1] * v[1];
    }
    let (mut ra, mut rb) = (sa[0] + sa[1], sb[0] + sb[1]);
    for ((p, q), v) in ar.iter().zip(br).zip(xr) {
        ra += p * v;
        rb += q * v;
    }
    (ra, rb)
}

// - structures section                                                               - //

/// Exact nested-dissection multifrontal 2x2 block Cholesky factor `P A P^T = L L^T`.
///
/// Structural invariants are machine-checked when the pattern is analysed: the ordering is a
/// bijection (Creusot `C15`), offsets are exact prefix sums (`C16`), and the dissection tree is
/// postordered with ascending below-diagonal rows (`C22`).
#[derive(Clone, Debug)]
pub struct BlockNdCholesky {
    sym: Arc<NdSymbolic>,
    /// Supernode panels (column-major, `2k` columns of `2(k + b)` rows, diagonal included).
    panels: Vec<f64>,
    /// Reciprocals of the scalar diagonal of `L` (new numbering).
    dinv: Vec<f64>,
}

impl BlockNdCholesky {
    // functions
    /// Factors `mat` on the analysis `sym`; `Ok(None)` if a pivot fails the SPD check.
    fn factor(
        sym: Arc<NdSymbolic>,
        mat: &Bsr2x2MatrixF64,
    ) -> Result<Option<Self>, NeutronicsError> {
        let n_sn = sym.n_supernodes();
        let mut panels = vec![0.0_f64; sym.panel_ptr[n_sn]];
        let roots: Vec<usize> = (0..n_sn)
            .filter(|&s| sym.sn_parent[s] == NO_PARENT)
            .collect();
        let (root_panels, rest) = split_subtrees(&sym, &roots, &mut panels)?;
        if !rest.is_empty() {
            return Err(layout_err("root subtrees do not cover the factor buffer"));
        }
        let total_work: usize = roots.iter().map(|&r| sym.work[r]).sum();
        let results: Vec<Option<Vec<f64>>> =
            if roots.len() > 1 && total_work >= ND_PAR_SUBTREE_MACS {
                roots
                    .par_iter()
                    .zip(root_panels.into_par_iter())
                    .map(|(&r, sl)| factor_subtree(&sym, mat, r, sl))
                    .collect::<Result<_, _>>()?
            } else {
                roots
                    .iter()
                    .zip(root_panels)
                    .map(|(&r, sl)| factor_subtree(&sym, mat, r, sl))
                    .collect::<Result<_, _>>()?
            };
        if results.iter().any(Option::is_none) {
            return Ok(None);
        }
        let mut dinv = vec![0.0_f64; 2 * sym.nc];
        for s in 0..n_sn {
            let a = sym.sn_start[s];
            let kk = 2 * (sym.sn_start[s + 1] - a);
            let m = kk + 2 * (sym.row_ptr[s + 1] - sym.row_ptr[s]);
            let panel = &panels[sym.panel_ptr[s]..sym.panel_ptr[s + 1]];
            for j in 0..kk {
                dinv[2 * a + j] = 1.0 / panel[j * m + j];
            }
        }
        Ok(Some(Self { sym, panels, dinv }))
    }

    /// Number of cells (2x2 block rows) in the factor.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.sym.nc
    }

    /// Stored 2x2 blocks of `L` (dense supernode panels, diagonal blocks included).
    #[must_use]
    pub fn stored_blocks(&self) -> usize {
        self.sym.storage_blocks
    }

    /// Estimated factorization work in 2x2 block multiply-adds.
    #[must_use]
    pub fn factor_block_macs(&self) -> usize {
        self.sym.factor_macs
    }

    /// Returns `(panel, col_offset, n_own_scalars, below_rows)` for supernode `s`.
    fn panel(&self, s: usize) -> (&[f64], usize, usize, &[u32]) {
        let sym = &self.sym;
        let a = sym.sn_start[s];
        let kk = 2 * (sym.sn_start[s + 1] - a);
        let rows = sym.rows_of(s);
        (
            &self.panels[sym.panel_ptr[s]..sym.panel_ptr[s + 1]],
            2 * a,
            kk,
            rows,
        )
    }

    /// Dense forward sweep of supernode `s` on its front work vector `w` (own columns first): the
    /// own values become `L_SS^{-1} w_S` and the below rows accumulate `-L_BS` times them.
    fn forward_front(&self, s: usize, w: &mut [f64]) {
        let (panel, off, kk, rows) = self.panel(s);
        let m = kk + 2 * rows.len();
        for j in (0..kk).step_by(2) {
            let c0 = &panel[j * m..(j + 1) * m];
            let c1 = &panel[(j + 1) * m..(j + 2) * m];
            let w0 = w[j] * self.dinv[off + j];
            let w1 = (w[j + 1] - c0[j + 1] * w0) * self.dinv[off + j + 1];
            w[j] = w0;
            w[j + 1] = w1;
            for ((wr, &a), &b) in
                w[j + 2..m].iter_mut().zip(&c0[j + 2..]).zip(&c1[j + 2..])
            {
                *wr -= a * w0 + b * w1;
            }
        }
    }

    /// Dense backward sweep of supernode `s` on `w` (own columns first, below rows already holding
    /// the solved ancestor values).
    fn backward_front(&self, s: usize, w: &mut [f64]) {
        let (panel, off, kk, rows) = self.panel(s);
        let m = kk + 2 * rows.len();
        for j in (0..kk).step_by(2).rev() {
            let c0 = &panel[j * m..(j + 1) * m];
            let c1 = &panel[(j + 1) * m..(j + 2) * m];
            let (s0, s1) = dot2(&c0[j + 2..], &c1[j + 2..], &w[j + 2..m]);
            let w1 = (w[j + 1] - s1) * self.dinv[off + j + 1];
            let w0 = (w[j] - s0 - c0[j + 1] * w1) * self.dinv[off + j];
            w[j] = w0;
            w[j + 1] = w1;
        }
    }

    /// Forward substitution on the subtree rooted at `s`. `y` holds the subtree's columns (own
    /// columns last) and `ws` its work vectors (own last). On return the own work vector's below
    /// rows hold the subtree's contribution to its ancestors. Sibling subtrees touch disjoint
    /// data, so large ones run in parallel; the combination order is fixed, so the result does
    /// not depend on scheduling.
    fn forward_subtree(&self, s: usize, y: &mut [f64], ws: &mut [f64]) {
        let sym = &*self.sym;
        let kids = sym.children_of(s);
        let (kid_y, own_y) = split_columns(sym, kids, y);
        let Ok((kid_ws, own_w)) = split_by(&sym.front_ptr, &sym.subtree_first, kids, ws)
        else {
            return;
        };
        let mut kid_ws = kid_ws;
        if kids.len() > 1 && sym.subtree_panel_scalars(s) >= ND_PAR_SOLVE_SCALARS {
            kids.par_iter()
                .zip(kid_y.into_par_iter())
                .zip(kid_ws.par_iter_mut())
                .for_each(|((&c, yc), wc)| self.forward_subtree(c, yc, wc));
        } else {
            for ((&c, yc), wc) in kids.iter().zip(kid_y).zip(kid_ws.iter_mut()) {
                self.forward_subtree(c, yc, wc);
            }
        }
        let kk = own_y.len();
        own_w[..kk].copy_from_slice(own_y);
        own_w[kk..].fill(0.0);
        for (&c, wc) in kids.iter().zip(&kid_ws) {
            let kc = 2 * (sym.sn_start[c + 1] - sym.sn_start[c]);
            let mc = sym.front_ptr[c + 1] - sym.front_ptr[c];
            let contrib = &wc[wc.len() - mc + kc..];
            for (i, &p32) in sym.rows_pos_of(c).iter().enumerate() {
                let p = 2 * u32_to_usize(p32);
                own_w[p] += contrib[2 * i];
                own_w[p + 1] += contrib[2 * i + 1];
            }
        }
        self.forward_front(s, own_w);
        own_y.copy_from_slice(&own_w[..kk]);
    }

    /// Backward substitution on the subtree rooted at `s`; the own work vector's below rows must
    /// already hold the solved values of the supernode's below-diagonal rows.
    fn backward_subtree(&self, s: usize, y: &mut [f64], ws: &mut [f64]) {
        let sym = &*self.sym;
        let kids = sym.children_of(s);
        let (kid_y, own_y) = split_columns(sym, kids, y);
        let Ok((mut kid_ws, own_w)) =
            split_by(&sym.front_ptr, &sym.subtree_first, kids, ws)
        else {
            return;
        };
        let kk = own_y.len();
        own_w[..kk].copy_from_slice(own_y);
        self.backward_front(s, own_w);
        own_y.copy_from_slice(&own_w[..kk]);
        for (&c, wc) in kids.iter().zip(kid_ws.iter_mut()) {
            let kc = 2 * (sym.sn_start[c + 1] - sym.sn_start[c]);
            let mc = sym.front_ptr[c + 1] - sym.front_ptr[c];
            let start = wc.len() - mc + kc;
            for (i, &p32) in sym.rows_pos_of(c).iter().enumerate() {
                let p = 2 * u32_to_usize(p32);
                wc[start + 2 * i] = own_w[p];
                wc[start + 2 * i + 1] = own_w[p + 1];
            }
        }
        if kids.len() > 1 && sym.subtree_panel_scalars(s) >= ND_PAR_SOLVE_SCALARS {
            kids.par_iter()
                .zip(kid_y.into_par_iter())
                .zip(kid_ws.into_par_iter())
                .for_each(|((&c, yc), wc)| self.backward_subtree(c, yc, wc));
        } else {
            for ((&c, yc), wc) in kids.iter().zip(kid_y).zip(kid_ws) {
                self.backward_subtree(c, yc, wc);
            }
        }
    }

    /// Sequential in-place forward sweep over all supernodes (small factors: no recursion).
    fn forward_seq(&self, y: &mut [f64], w_buf: &mut [f64]) {
        for s in 0..self.sym.n_supernodes() {
            let (_, off, kk, rows) = self.panel(s);
            let m = kk + 2 * rows.len();
            let w = &mut w_buf[..m];
            w[..kk].copy_from_slice(&y[off..off + kk]);
            w[kk..].fill(0.0);
            self.forward_front(s, w);
            y[off..off + kk].copy_from_slice(&w[..kk]);
            for (i, &r) in rows.iter().enumerate() {
                let r2 = 2 * u32_to_usize(r);
                y[r2] += w[kk + 2 * i];
                y[r2 + 1] += w[kk + 2 * i + 1];
            }
        }
    }

    /// Sequential in-place backward sweep over all supernodes (small factors: no recursion).
    fn backward_seq(&self, y: &mut [f64], w_buf: &mut [f64]) {
        for s in (0..self.sym.n_supernodes()).rev() {
            let (_, off, kk, rows) = self.panel(s);
            let m = kk + 2 * rows.len();
            let w = &mut w_buf[..m];
            w[..kk].copy_from_slice(&y[off..off + kk]);
            for (i, &r) in rows.iter().enumerate() {
                let r2 = 2 * u32_to_usize(r);
                w[kk + 2 * i] = y[r2];
                w[kk + 2 * i + 1] = y[r2 + 1];
            }
            self.backward_front(s, w);
            y[off..off + kk].copy_from_slice(&w[..kk]);
        }
    }

    /// Forward or backward substitution on the permuted vector `y`: the sequential sweep for
    /// small factors, otherwise the subtree-parallel recursion.
    fn sweep(&self, y: &mut [f64], ws: &mut [f64], forward: bool) {
        let sym = &*self.sym;
        if sym.panel_ptr[sym.n_supernodes()] < ND_SEQ_SOLVE_SCALARS {
            if forward {
                self.forward_seq(y, ws);
            } else {
                self.backward_seq(y, ws);
            }
        } else {
            self.for_each_root(y, ws, forward);
        }
    }

    /// Runs `f` on every root subtree (in parallel when there are several large ones).
    fn for_each_root(&self, y: &mut [f64], ws: &mut [f64], forward: bool) {
        let sym = &*self.sym;
        let roots: Vec<usize> = (0..sym.n_supernodes())
            .filter(|&s| sym.sn_parent[s] == NO_PARENT)
            .collect();
        let (root_y, _) = split_columns(sym, &roots, y);
        let Ok((root_ws, _)) = split_by(&sym.front_ptr, &sym.subtree_first, &roots, ws)
        else {
            return;
        };
        let run = |(&r, (yr, wr)): (&usize, (&mut [f64], &mut [f64]))| {
            if forward {
                self.forward_subtree(r, yr, wr);
            } else {
                self.backward_subtree(r, yr, wr);
            }
        };
        if roots.len() > 1 && sym.panel_ptr[sym.n_supernodes()] >= ND_PAR_SOLVE_SCALARS {
            roots
                .par_iter()
                .zip(root_y.into_par_iter().zip(root_ws.into_par_iter()))
                .for_each(run);
        } else {
            roots
                .iter()
                .zip(root_y.into_iter().zip(root_ws))
                .for_each(run);
        }
    }

    /// Gathers a cell-interleaved `2 * n_cells` vector into the dissected column ordering.
    fn permute_in(&self, r: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0_f64; 2 * self.sym.nc];
        for (new, &old) in self.sym.perm.iter().enumerate() {
            y[2 * new] = r[2 * old];
            y[2 * new + 1] = r[2 * old + 1];
        }
        y
    }

    /// Scatters a dissected `2 * n_cells` vector back into the original cell-interleaved ordering.
    fn permute_out(&self, y: &[f64], z: &mut [f64]) {
        for (new, &old) in self.sym.perm.iter().enumerate() {
            z[2 * old] = y[2 * new];
            z[2 * old + 1] = y[2 * new + 1];
        }
    }

    /// Applies the exact inverse `z = A^{-1} r` (up to rounding).
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * n_cells`.
    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        assert!(r.len() == 2 * self.sym.nc && z.len() == 2 * self.sym.nc);
        let mut y = self.permute_in(r);
        let mut ws = vec![0.0_f64; self.sym.front_ptr[self.sym.n_supernodes()]];
        self.sweep(&mut y, &mut ws, true);
        self.sweep(&mut y, &mut ws, false);
        self.permute_out(&y, z);
    }

    /// [`Self::apply`] returning `(forward_ns, backward_ns)` wall times.
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * n_cells`.
    pub(crate) fn apply_timed(&self, r: &[f64], z: &mut [f64]) -> (u64, u64) {
        assert!(r.len() == 2 * self.sym.nc && z.len() == 2 * self.sym.nc);
        let t0 = std::time::Instant::now();
        let mut y = self.permute_in(r);
        let mut ws = vec![0.0_f64; self.sym.front_ptr[self.sym.n_supernodes()]];
        self.sweep(&mut y, &mut ws, true);
        let fwd_ns = crate::krylov::elapsed_ns(t0);
        let t1 = std::time::Instant::now();
        self.sweep(&mut y, &mut ws, false);
        self.permute_out(&y, z);
        (fwd_ns, crate::krylov::elapsed_ns(t1))
    }
}

// - enumerations section                                                             - //

/// Exact block Cholesky chosen for `PrecondKind::Auto`.
pub(crate) enum ExactFactor {
    /// Reverse Cuthill-McKee envelope factor.
    Envelope(BlockEnvelopeCholesky),
    /// Nested-dissection multifrontal factor.
    Nd(BlockNdCholesky),
}

// - functions section                                                                - //

/// Builds the exact factor for `mat`: nested dissection where its cached pattern analysis
/// predicts a clearly cheaper admissible factor, otherwise the envelope factor; `Ok(None)` when
/// neither applies (callers fall back to `IC(0)`).
///
/// # Errors
/// Returns [`NeutronicsError`] if a structural invariant (`C15` / `C16` / `C22`) fails.
pub(crate) fn exact_factor(
    mat: &Bsr2x2MatrixF64,
) -> Result<Option<ExactFactor>, NeutronicsError> {
    let nc = u32_to_usize(mat.n_cells);
    if nc > 0 && nc <= ND_MAX_CELLS {
        let sym = symbolic_for(mat)?;
        if sym.prefer_nd {
            return Ok(BlockNdCholesky::factor(sym, mat)?.map(ExactFactor::Nd));
        }
    }
    Ok(BlockEnvelopeCholesky::try_build(mat)?.map(ExactFactor::Envelope))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_spd(nx: usize, ny: usize) -> Bsr2x2MatrixF64 {
        let nc = nx * ny;
        let mut indptr = vec![0_u32];
        let mut indices = Vec::new();
        let mut blocks = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let i = iy * nx + ix;
                let off = |a: usize, b: usize| {
                    let w = 0.01 * f64::from(u32::try_from(a.min(b) % 7).unwrap());
                    [-1.0 - w, -0.1, -0.1, -0.5]
                };
                let mut row: Vec<(usize, [f64; 4])> = Vec::new();
                if iy > 0 {
                    row.push((i - nx, off(i, i - nx)));
                }
                if ix > 0 {
                    row.push((i - 1, off(i, i - 1)));
                }
                row.push((i, [8.0, 0.4, 0.4, 6.0]));
                if ix + 1 < nx {
                    row.push((i + 1, off(i, i + 1)));
                }
                if iy + 1 < ny {
                    row.push((i + nx, off(i, i + nx)));
                }
                for (c, b) in row {
                    indices.push(u32::try_from(c).unwrap());
                    blocks.push(b);
                }
                indptr.push(u32::try_from(indices.len()).unwrap());
            }
        }
        Bsr2x2MatrixF64 {
            n_cells: u32::try_from(nc).unwrap(),
            indptr,
            indices,
            blocks,
        }
    }

    fn residual_rel(mat: &Bsr2x2MatrixF64, x: &[f64], b: &[f64]) -> f64 {
        let mut ax = vec![0.0; b.len()];
        mat.matvec(x, &mut ax);
        let num: f64 = ax
            .iter()
            .zip(b)
            .map(|(p, q)| (p - q) * (p - q))
            .sum::<f64>()
            .sqrt();
        let den: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        num / den
    }

    #[test]
    fn nd_factor_is_an_exact_inverse_and_matches_the_envelope() {
        let mat = grid_spd(41, 33);
        let sym = Arc::new(NdSymbolic::analyze(&mat).unwrap());
        let nd = BlockNdCholesky::factor(Arc::clone(&sym), &mat)
            .unwrap()
            .unwrap();
        let env = BlockEnvelopeCholesky::try_build(&mat).unwrap().unwrap();
        let n = 2 * u32_to_usize(mat.n_cells);
        let b: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.1 * f64::from(u32::try_from(i % 13).unwrap()))
            .collect();
        let (mut x_nd, mut x_env) = (vec![0.0; n], vec![0.0; n]);
        nd.apply(&b, &mut x_nd);
        env.apply(&b, &mut x_env);
        assert!(residual_rel(&mat, &x_nd, &b) < 1.0e-13);
        let diff: f64 = x_nd
            .iter()
            .zip(&x_env)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max);
        let scale: f64 = x_env.iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(diff <= 1.0e-12 * scale, "ND vs envelope max diff {diff}");
        assert!(nd.stored_blocks() < env.envelope_blocks());
        // Small factor -> sequential sweep; compare with the recursive path on the same factor.
        let mut y_rec = nd.permute_in(&b);
        let mut ws = vec![0.0_f64; nd.sym.front_ptr[nd.sym.n_supernodes()]];
        nd.for_each_root(&mut y_rec, &mut ws, true);
        nd.for_each_root(&mut y_rec, &mut ws, false);
        let mut x_rec = vec![0.0; n];
        nd.permute_out(&y_rec, &mut x_rec);
        let d2: f64 = x_rec
            .iter()
            .zip(&x_nd)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max);
        assert!(
            d2 <= 1.0e-12 * scale,
            "recursive vs sequential sweep diff {d2}"
        );
    }

    #[test]
    fn nd_handles_disconnected_isolated_and_tiny_patterns() {
        // Two grids plus two isolated cells in one block-diagonal matrix.
        let g1 = grid_spd(12, 9);
        let g2 = grid_spd(5, 4);
        let (n1, n2) = (u32_to_usize(g1.n_cells), u32_to_usize(g2.n_cells));
        let off2 = u32::try_from(n1).unwrap();
        let mut indptr = g1.indptr.clone();
        let mut indices = g1.indices.clone();
        let mut blocks = g1.blocks.clone();
        let base = *indptr.last().unwrap();
        indptr.extend(g2.indptr[1..].iter().map(|&p| p + base));
        indices.extend(g2.indices.iter().map(|&c| c + off2));
        blocks.extend(g2.blocks.iter().copied());
        for iso in 0..2_u32 {
            indices.push(off2 + u32::try_from(n2).unwrap() + iso);
            blocks.push([5.0, 0.2, 0.2, 3.0]);
            indptr.push(u32::try_from(indices.len()).unwrap());
        }
        let mat = Bsr2x2MatrixF64 {
            n_cells: u32::try_from(n1 + n2 + 2).unwrap(),
            indptr,
            indices,
            blocks,
        };
        for m in [&mat, &grid_spd(2, 3), &grid_spd(1, 1)] {
            let sym = Arc::new(NdSymbolic::analyze(m).unwrap());
            let nd = BlockNdCholesky::factor(sym, m).unwrap().unwrap();
            let n = 2 * u32_to_usize(m.n_cells);
            let b: Vec<f64> = (0..n)
                .map(|i| 0.5 + f64::from(u32::try_from(i % 5).unwrap()))
                .collect();
            let mut x = vec![0.0; n];
            nd.apply(&b, &mut x);
            assert!(residual_rel(m, &x, &b) < 1.0e-13);
        }
    }

    #[test]
    fn parallel_and_single_thread_factors_are_bitwise_identical() {
        let mat = grid_spd(90, 70);
        let sym = Arc::new(NdSymbolic::analyze(&mat).unwrap());
        assert!(sym.work[sym.n_supernodes() - 1] >= ND_PAR_SUBTREE_MACS);
        let par = BlockNdCholesky::factor(Arc::clone(&sym), &mat)
            .unwrap()
            .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let ser = pool
            .install(|| BlockNdCholesky::factor(Arc::clone(&sym), &mat))
            .unwrap()
            .unwrap();
        assert!(
            par.panels
                .iter()
                .zip(&ser.panels)
                .all(|(p, q)| p.to_bits() == q.to_bits())
        );
        // The subtree-parallel solves are deterministic too, and exact.
        let n = 2 * u32_to_usize(mat.n_cells);
        let b: Vec<f64> = (0..n)
            .map(|i| 1.0 - 0.01 * f64::from(u32::try_from(i % 31).unwrap()))
            .collect();
        let (mut x_par, mut x_ser) = (vec![0.0; n], vec![0.0; n]);
        par.apply(&b, &mut x_par);
        pool.install(|| ser.apply(&b, &mut x_ser));
        assert!(
            x_par
                .iter()
                .zip(&x_ser)
                .all(|(p, q)| p.to_bits() == q.to_bits())
        );
        assert!(residual_rel(&mat, &x_par, &b) < 1.0e-13);
    }

    #[test]
    fn selection_prefers_nd_on_wide_grids_and_envelope_on_strips() {
        let wide = NdSymbolic::analyze(&grid_spd(100, 80)).unwrap();
        assert!(wide.prefer_nd);
        let strip = NdSymbolic::analyze(&grid_spd(6, 80)).unwrap();
        assert!(!strip.prefer_nd);
        let mat = grid_spd(30, 25);
        let s1 = symbolic_for(&mat).unwrap();
        let s2 = symbolic_for(&mat).unwrap();
        assert!(Arc::ptr_eq(&s1, &s2));
    }

    fn grid3_spd(nx: usize, ny: usize, nz: usize) -> Bsr2x2MatrixF64 {
        let nc = nx * ny * nz;
        let mut indptr = vec![0_u32];
        let mut indices = Vec::new();
        let mut blocks = Vec::new();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = (iz * ny + iy) * nx + ix;
                    let mut row: Vec<usize> = Vec::new();
                    if iz > 0 {
                        row.push(i - nx * ny);
                    }
                    if iy > 0 {
                        row.push(i - nx);
                    }
                    if ix > 0 {
                        row.push(i - 1);
                    }
                    row.push(i);
                    if ix + 1 < nx {
                        row.push(i + 1);
                    }
                    if iy + 1 < ny {
                        row.push(i + nx);
                    }
                    if iz + 1 < nz {
                        row.push(i + nx * ny);
                    }
                    for c in row {
                        indices.push(u32::try_from(c).unwrap());
                        blocks.push(if c == i {
                            [12.0, 0.4, 0.4, 9.0]
                        } else {
                            [-1.0, -0.1, -0.1, -0.5]
                        });
                    }
                    indptr.push(u32::try_from(indices.len()).unwrap());
                }
            }
        }
        Bsr2x2MatrixF64 {
            n_cells: u32::try_from(nc).unwrap(),
            indptr,
            indices,
            blocks,
        }
    }

    #[test]
    fn three_dimensional_grids_stay_on_the_iterative_path() {
        // 3D separators make the dense fronts explode (here 7.0 M stored blocks, 1.8 G block
        // multiply-adds): the analysis must reject ND, leaving these meshes on `IC(0)`.
        let sym = NdSymbolic::analyze(&grid3_spd(26, 26, 60)).unwrap();
        assert!(!sym.prefer_nd);
        assert!(sym.storage_blocks > ND_MAX_STORAGE_BLOCKS);
    }

    #[test]
    fn non_spd_matrix_is_rejected_without_error() {
        let mut mat = grid_spd(20, 20);
        for (k, blk) in mat.blocks.iter_mut().enumerate() {
            if k % 5 == 0 {
                blk[0] = -1.0;
            }
        }
        let sym = Arc::new(NdSymbolic::analyze(&mat).unwrap());
        assert!(BlockNdCholesky::factor(sym, &mat).unwrap().is_none());
    }
}
