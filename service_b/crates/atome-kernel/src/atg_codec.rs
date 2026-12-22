// SPDX-License-Identifier: MIT

//! Creusot-verified `.atgtt` (`ATOMEATG` v1) binary trajectory header, slice-advance, and
//! payload-bounds validator (`C45`).
//!
//! Matches `C38` (`hdf5_schema.rs`) boundary discipline so `atome-neutronics::atg::trajectory`
//! rejects truncated headers, wrong magic/version/mode tags, inconsistent TT metadata counts,
//! and oversized or overflowing payload allocations without panicking.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Magic bytes prefixing every binary `.atgtt` trajectory archive (`b"ATOMEATG"`).
pub const ATG_TT_MAGIC: [u8; 8] = [65, 84, 79, 77, 69, 65, 84, 71];

/// Supported binary schema version of `.atgtt` archives.
pub const ATG_TT_VERSION: u32 = 1;

/// Fixed byte length of the `.atgtt` header (`8` magic + `4` version + `1` mode tag).
pub const ATG_TT_HEADER_LEN: usize = 13;

/// Maximum supported tensor order inside a `.atgtt` archive.
pub const ATG_TT_MAX_MODES: usize = 16;

/// Safe upper bound on `f64` elements read from a single `.atgtt` core or dense payload.
pub const ATG_TT_MAX_ELEMS: usize = 64 * 1024 * 1024;

// - functions section                                                                - //

/// Checked sequential cursor advance `pos + len <= total` without `usize` overflow (`C45`).
#[ensures(match result {
    Some(end) => pos@ + len@ <= total@ && pos@ + len@ <= usize::MAX@
        && end@ == pos@ + len@ && pos@ <= end@ && end@ <= total@,
    None => pos@ + len@ > total@ || pos@ + len@ > usize::MAX@,
})]
#[must_use]
pub fn checked_slice_advance(pos: usize, len: usize, total: usize) -> Option<usize> {
    let end = pos.checked_add(len)?;
    if end > total {
        return None;
    }
    Some(end)
}

/// Validates the fixed 13-byte `.atgtt` header (`ATOMEATG`, LE version `1`, mode tag `0`/`1`)
/// and returns `Some(is_tt)` iff valid (`C45`).
#[ensures(match result {
    Some(is_tt) => bytes@.len() >= ATG_TT_HEADER_LEN@
        && bytes@[0]@ == 65 && bytes@[1]@ == 84 && bytes@[2]@ == 79 && bytes@[3]@ == 77
        && bytes@[4]@ == 69 && bytes@[5]@ == 65 && bytes@[6]@ == 84 && bytes@[7]@ == 71
        && bytes@[8]@ == 1 && bytes@[9]@ == 0 && bytes@[10]@ == 0 && bytes@[11]@ == 0
        && (bytes@[12]@ == 0 || bytes@[12]@ == 1)
        && is_tt == (bytes@[12]@ == 1),
    None => bytes@.len() < ATG_TT_HEADER_LEN@
        || !(bytes@[0]@ == 65 && bytes@[1]@ == 84 && bytes@[2]@ == 79 && bytes@[3]@ == 77
            && bytes@[4]@ == 69 && bytes@[5]@ == 65 && bytes@[6]@ == 84 && bytes@[7]@ == 71)
        || !(bytes@[8]@ == 1 && bytes@[9]@ == 0 && bytes@[10]@ == 0 && bytes@[11]@ == 0)
        || !(bytes@[12]@ == 0 || bytes@[12]@ == 1),
})]
#[must_use]
pub fn validate_atgtt_header(bytes: &[u8]) -> Option<bool> {
    if bytes.len() < ATG_TT_HEADER_LEN {
        return None;
    }
    if bytes[0] != 65
        || bytes[1] != 84
        || bytes[2] != 79
        || bytes[3] != 77
        || bytes[4] != 69
        || bytes[5] != 65
        || bytes[6] != 84
        || bytes[7] != 71
    {
        return None;
    }
    if bytes[8] != 1 || bytes[9] != 0 || bytes[10] != 0 || bytes[11] != 0 {
        return None;
    }
    let tag = bytes[12];
    if tag == 0 {
        Some(false)
    } else if tag == 1 {
        Some(true)
    } else {
        None
    }
}

/// Validates structural consistency of TT archive metadata array lengths (`C45`).
#[ensures(result == (2 <= ndims@ && ndims@ <= ATG_TT_MAX_MODES@
    && nperm@ == ndims@ && nranks@ == ndims@ - 1 && ncores@ == ndims@))]
#[must_use]
#[allow(
    clippy::manual_range_contains,
    reason = "Creusot Coma proof session requires explicit range comparisons"
)]
pub fn validate_atgtt_tt_meta(
    ndims: usize,
    nperm: usize,
    nranks: usize,
    ncores: usize,
) -> bool {
    ndims >= 2
        && ndims <= ATG_TT_MAX_MODES
        && nperm == ndims
        && nranks == ndims - 1
        && ncores == ndims
}

/// Computes the exact byte size `count * 8` of an `f64` payload capped at `max_elems` (`C45`).
#[ensures(match result {
    Some(nbytes) => count@ <= max_elems@ && count@ * 8 <= usize::MAX@
        && nbytes@ == count@ * 8,
    None => count@ > max_elems@ || count@ * 8 > usize::MAX@,
})]
#[must_use]
pub fn checked_atgtt_f64_payload_bytes(count: usize, max_elems: usize) -> Option<usize> {
    if count > max_elems {
        return None;
    }
    count.checked_mul(8)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c45_atgtt_header_meta_and_payload_guards() {
        let mut hdr = Vec::from(ATG_TT_MAGIC);
        hdr.extend_from_slice(&ATG_TT_VERSION.to_le_bytes());
        hdr.push(1);
        assert_eq!(validate_atgtt_header(&hdr), Some(true));
        hdr[12] = 0;
        assert_eq!(validate_atgtt_header(&hdr), Some(false));
        hdr[12] = 2;
        assert_eq!(validate_atgtt_header(&hdr), None);
        hdr[12] = 1;
        hdr[8] = 2;
        assert_eq!(validate_atgtt_header(&hdr), None);
        hdr[8] = 1;
        hdr[0] = b'X';
        assert_eq!(validate_atgtt_header(&hdr), None);
        assert_eq!(validate_atgtt_header(&hdr[..12]), None);

        assert_eq!(checked_slice_advance(4, 9, 13), Some(13));
        assert_eq!(checked_slice_advance(5, 9, 13), None);
        assert_eq!(checked_slice_advance(usize::MAX, 1, usize::MAX), None);

        assert!(validate_atgtt_tt_meta(4, 4, 3, 4));
        assert!(!validate_atgtt_tt_meta(1, 1, 0, 1));
        assert!(!validate_atgtt_tt_meta(4, 4, 4, 4));
        assert!(!validate_atgtt_tt_meta(ATG_TT_MAX_MODES + 1, 17, 16, 17));

        assert_eq!(
            checked_atgtt_f64_payload_bytes(10, ATG_TT_MAX_ELEMS),
            Some(80)
        );
        assert_eq!(
            checked_atgtt_f64_payload_bytes(ATG_TT_MAX_ELEMS + 1, ATG_TT_MAX_ELEMS),
            None
        );
        assert_eq!(
            checked_atgtt_f64_payload_bytes(usize::MAX, usize::MAX),
            None
        );
    }
}
