// SPDX-License-Identifier: MIT

//! Creusot-verified Anderson Acceleration ring-buffer indexing & depth bounds (Milestone 5, C13).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 5.3 (`alg:anderson-picard`):
//! - Proves Anderson history depth `m_k = min(iter_k, m_aa)` satisfies `0 <= m_k <= iter_k`
//!   and `m_k <= m_aa`;
//! - Proves overflow-free circular ring-buffer push and age-ordered column lookup strictly
//!   inside `[0, m_aa)`, preventing wraparound or slab offset panics.

use creusot_std::prelude::*;

// - functions section                                                                - //

/// Computes Anderson Acceleration active history width `m_k = min(iter_k, m_aa)`.
#[requires(m_aa@ >= 1)]
#[ensures(result@ <= iter_k@ && result@ <= m_aa@)]
#[ensures(result@ == if iter_k@ < m_aa@ { iter_k@ } else { m_aa@ })]
#[must_use]
pub fn anderson_depth(iter_k: usize, m_aa: usize) -> usize {
    if iter_k < m_aa { iter_k } else { m_aa }
}

/// Pushes one new `(Delta f, Delta x)` column into an overflow-free circular ring of capacity `m_aa`.
///
/// Returns `(write_slot, new_head, new_len)` where `head` always tracks the oldest live slot,
/// `write_slot` receives the newest column, and all arithmetic avoids `head + len` overflow even at `usize::MAX`.
#[requires(m_aa@ >= 1 && head@ < m_aa@ && len@ <= m_aa@)]
#[ensures(result.0@ < m_aa@ && result.1@ < m_aa@ && result.2@ <= m_aa@)]
#[ensures(len@ < m_aa@ ==>
    result.2@ == len@ + 1
    && result.1@ == head@
    && ((head@ + len@ < m_aa@ && result.0@ == head@ + len@)
        || (head@ + len@ >= m_aa@ && result.0@ == head@ + len@ - m_aa@)))]
#[ensures(len@ == m_aa@ ==>
    result.2@ == m_aa@
    && result.0@ == head@
    && ((head@ + 1 < m_aa@ && result.1@ == head@ + 1)
        || (head@ + 1 == m_aa@ && result.1@ == 0)))]
#[must_use]
pub fn anderson_ring_push(head: usize, len: usize, m_aa: usize) -> (usize, usize, usize) {
    if len < m_aa {
        let tail_cap = m_aa - head;
        let write_slot = if len < tail_cap {
            head + len
        } else {
            len - tail_cap
        };
        (write_slot, head, len + 1)
    } else {
        let write_slot = head;
        let next_head = if head + 1 < m_aa { head + 1 } else { 0 };
        (write_slot, next_head, m_aa)
    }
}

/// Maps logical age index `age_idx in [0, len)` (`0` = oldest, `len - 1` = newest) to its
/// physical ring-buffer slot `< m_aa` without intermediate addition overflow.
#[requires(m_aa@ >= 1 && head@ < m_aa@ && len@ <= m_aa@ && age_idx@ < len@)]
#[ensures(result@ < m_aa@)]
#[ensures((head@ + age_idx@ < m_aa@ && result@ == head@ + age_idx@)
    || (head@ + age_idx@ >= m_aa@ && result@ == head@ + age_idx@ - m_aa@))]
#[must_use]
pub fn anderson_ring_col(head: usize, len: usize, m_aa: usize, age_idx: usize) -> usize {
    let _ = len;
    let tail_cap = m_aa - head;
    if age_idx < tail_cap {
        head + age_idx
    } else {
        age_idx - tail_cap
    }
}

/// Computes checked flat slab byte/element offset `slot * vec_len`, proving exact product when `Some`.
#[requires(m_aa@ >= 1 && slot@ < m_aa@)]
#[ensures(match result {
    Some(off) => off@ == slot@ * vec_len@ && slot@ * vec_len@ <= usize::MAX@,
    None => slot@ * vec_len@ > usize::MAX@,
})]
#[must_use]
pub fn anderson_col_offset(slot: usize, vec_len: usize, m_aa: usize) -> Option<usize> {
    let _ = m_aa;
    slot.checked_mul(vec_len)
}
