// SPDX-License-Identifier: MIT

//! Pure-Rust analyzer for macOS `xctrace` XML exports (`time-profile` and `MetricAggregationForProcess`),
//! with batched `c++filt` demangling and `atos` source-line attribution.
//!
//! Resolves `xctrace`'s `id`/`ref` XML deduplication tables inline in a single pass per export.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};

use atome_kernel::cast::u64_to_f64;

// - structures section                                                               - //

/// Parsed `<frame>` symbol entry from an `xctrace` backtrace table.
#[derive(Clone, Debug)]
struct FrameEntry {
    name: String,
    addr: String,
    binary_id: Option<u64>,
}

/// Loaded binary metadata (`name` and hex `load-addr`) referenced by `atos`.
#[derive(Clone, Debug)]
struct BinaryEntry {
    name: String,
    load_addr: String,
}

/// Interning tables for `xctrace` XML `id`/`ref` deduplication across `<row>` entries.
#[derive(Clone, Debug, Default)]
pub(crate) struct TraceTables {
    binaries: HashMap<u64, BinaryEntry>,
    frames: HashMap<u64, FrameEntry>,
    backtraces: HashMap<u64, Vec<u64>>,
    weights: HashMap<u64, u64>,
}

/// Apple PMU top-down pipeline slot breakdown from `MetricAggregationForProcess` XML.
#[derive(Clone, Debug, Default)]
pub(crate) struct HardwareCounters {
    pub(crate) total_cycles: u64,
    pub(crate) useful: f64,
    pub(crate) discarded: f64,
    pub(crate) delivery: f64,
    pub(crate) processing: f64,
    pub(crate) precise_samples: usize,
}

/// Aggregated `ProcessCPUUsage` percentage buckets (`avg_pct` and `peak_pct` in `[%]`).
#[derive(Clone, Debug, Default)]
pub(crate) struct CpuUsageStats {
    pub(crate) avg_pct: f64,
    pub(crate) peak_pct: f64,
    pub(crate) buckets: usize,
}

/// Cumulative P-core vs. E-core residency `[ns]` parsed from `CoreTypeByProcess`.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoreTypeStats {
    pub(crate) p_ns: u64,
    pub(crate) e_ns: u64,
}

/// Delta-accumulated `kdebug` PMU cycles and retired instructions for IPC estimation.
#[derive(Clone, Debug, Default)]
pub(crate) struct PmcIpcStats {
    pub(crate) cycles: u64,
    pub(crate) instructions: u64,
    pub(crate) ticks: usize,
}

/// Aggregated stall weight `[ns]` keyed by remark label and demangled leaf symbol.
#[derive(Clone, Debug)]
pub(crate) struct StallStat {
    pub(crate) remark: String,
    pub(crate) symbol: String,
    pub(crate) weight_ns: u64,
}

/// Optional auxiliary hardware and OS metrics merged into the printed trace report.
#[derive(Clone, Debug, Default)]
pub(crate) struct ExtraTraceMetrics {
    pub(crate) counters: Option<HardwareCounters>,
    pub(crate) cpu_usage: Option<CpuUsageStats>,
    pub(crate) core_type: Option<CoreTypeStats>,
    pub(crate) ipc: Option<PmcIpcStats>,
    pub(crate) stalls: Vec<StallStat>,
}

/// Demangled symbol with self and inclusive sampled times `[ns]`.
#[derive(Clone, Debug)]
pub(crate) struct SymbolStat {
    pub(crate) demangled: String,
    pub(crate) self_ns: u64,
    pub(crate) incl_ns: u64,
}

/// Aggregated `time-profile` call-stack summary including leaf symbols, caller-to-leaf edges, and address map.
#[derive(Clone, Debug)]
pub(crate) struct TraceSummary {
    pub(crate) total_ns: u64,
    pub(crate) sample_count: usize,
    pub(crate) leaf_symbols: Vec<SymbolStat>,
    pub(crate) edges: Vec<(String, String, u64)>,
    pub(crate) leaf_addrs: HashMap<u64, u64>,
    pub(crate) tables: TraceTables,
}

// - functions section                                                                - //

/// Decodes the five standard XML character entities when `&` is present.
fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Extracts and XML-unescapes the double-quoted attribute value for `key` from an opening tag slice.
fn extract_attr(tag: &str, key: &str) -> Option<String> {
    let dq = format!("{key}=\"");
    if let Some(pos) = tag.find(&dq) {
        let rest = &tag[pos + dq.len()..];
        if let Some(end) = rest.find('"') {
            return Some(unescape_xml(&rest[..end]));
        }
    }
    None
}

/// Extracts a double-quoted XML attribute and parses it as `u64`.
fn extract_attr_u64(tag: &str, key: &str) -> Option<u64> {
    extract_attr(tag, key).and_then(|v| v.parse::<u64>().ok())
}

/// Returns the trimmed inner text between the first `>` and `</tag_name>`.
fn extract_tag_text(slice: &str, tag_name: &str) -> Option<String> {
    let close = format!("</{tag_name}>");
    let gt = slice.find('>')?;
    let end = slice[gt + 1..].find(&close)?;
    Some(slice[gt + 1..gt + 1 + end].trim().to_string())
}

/// Parses a `<weight>` element `[ns]`, resolving `ref` lookups and caching `id` definitions.
fn parse_weight(row: &str, tables: &mut TraceTables) -> u64 {
    let Some(start) = row.find("<weight") else {
        return 0;
    };
    let sub = &row[start..];
    let Some(gt) = sub.find('>') else {
        return 0;
    };
    let open = &sub[..=gt];
    if open.ends_with("/>") {
        if let Some(r) = extract_attr_u64(open, "ref") {
            return tables.weights.get(&r).copied().unwrap_or(0);
        }
        return 0;
    }
    let val = extract_tag_text(sub, "weight")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    if let Some(id) = extract_attr_u64(open, "id") {
        tables.weights.insert(id, val);
    }
    val
}

/// Parses a `<binary>` element and registers its `id` in `tables.binaries`.
fn parse_binary_tag(sub: &str, tables: &mut TraceTables) -> Option<u64> {
    let gt = sub.find('>')?;
    let open = &sub[..=gt];
    if let Some(r) = extract_attr_u64(open, "ref") {
        return Some(r);
    }
    let id = extract_attr_u64(open, "id")?;
    let name = extract_attr(open, "name").unwrap_or_default();
    let load_addr = extract_attr(open, "load-addr").unwrap_or_default();
    tables.binaries.insert(id, BinaryEntry { name, load_addr });
    Some(id)
}

/// Parses a `<tagged-backtrace>` element into interned frame IDs (index 0 is the leaf frame).
fn parse_backtrace(row: &str, tables: &mut TraceTables) -> Option<u64> {
    let start = row.find("<tagged-backtrace")?;
    let sub = &row[start..];
    let gt = sub.find('>')?;
    let open = &sub[..=gt];
    if let Some(r) = extract_attr_u64(open, "ref") {
        return Some(r);
    }
    let bt_id = extract_attr_u64(open, "id")?;
    let bt_end = sub.find("</tagged-backtrace>")?;
    let body = &sub[gt + 1..bt_end];

    let mut frame_ids = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = body[cursor..].find("<frame") {
        let f_start = cursor + rel;
        let f_sub = &body[f_start..];
        let Some(f_gt) = f_sub.find('>') else {
            break;
        };
        let f_open = &f_sub[..=f_gt];
        if f_open.ends_with("/>") {
            if let Some(fid) = extract_attr_u64(f_open, "ref") {
                frame_ids.push(fid);
            }
            cursor = f_start + f_gt + 1;
            continue;
        }
        let Some(f_close_rel) = f_sub[f_gt + 1..].find("</frame>") else {
            cursor = f_start + f_gt + 1;
            continue;
        };
        let f_inner = &f_sub[f_gt + 1..f_gt + 1 + f_close_rel];
        let binary_id = f_inner
            .find("<binary")
            .and_then(|b| parse_binary_tag(&f_inner[b..], tables));
        if let Some(fid) = extract_attr_u64(f_open, "id") {
            let name =
                extract_attr(f_open, "name").unwrap_or_else(|| "<unknown>".to_string());
            let addr = extract_attr(f_open, "addr").unwrap_or_default();
            tables.frames.insert(
                fid,
                FrameEntry {
                    name,
                    addr,
                    binary_id,
                },
            );
            frame_ids.push(fid);
        }
        cursor = f_start + f_gt + 1 + f_close_rel + "</frame>".len();
    }
    tables.backtraces.insert(bt_id, frame_ids);
    Some(bt_id)
}

/// Demangles symbols in one `c++filt` invocation without pipe deadlock (writes `stdin` on a
/// scoped worker thread while draining `stdout` concurrently), falling back to raw names if
/// unavailable.
fn demangle_batch(raw_names: &[String]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if raw_names.is_empty() {
        return map;
    }
    let Ok(mut child) = Command::new("c++filt")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    else {
        for r in raw_names {
            map.insert(r.clone(), r.clone());
        }
        return map;
    };
    let stdin_opt = child.stdin.take();
    let out_res = std::thread::scope(|s| {
        if let Some(mut stdin) = stdin_opt {
            s.spawn(move || {
                for r in raw_names {
                    if stdin.write_all(r.as_bytes()).is_err()
                        || stdin.write_all(b"\n").is_err()
                    {
                        break;
                    }
                }
            });
        }
        child.wait_with_output()
    });
    if let Ok(out) = out_res
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        for (raw, dem) in raw_names.iter().zip(stdout.lines()) {
            map.insert(raw.clone(), dem.trim().to_string());
        }
    }
    for r in raw_names {
        map.entry(r.clone()).or_insert_with(|| r.clone());
    }
    map
}

/// Parses an `xctrace` `time-profile` XML export into sorted self/inclusive symbol stats and edges.
pub(crate) fn parse_time_profile_xml(xml: &str) -> TraceSummary {
    let mut tables = TraceTables::default();
    let mut bt_weights: HashMap<u64, u64> = HashMap::new();
    let mut sample_count = 0usize;
    let mut cursor = 0usize;

    while let Some(rel) = xml[cursor..].find("<row>") {
        let r_start = cursor + rel + "<row>".len();
        let Some(r_end_rel) = xml[r_start..].find("</row>") else {
            break;
        };
        let row = &xml[r_start..r_start + r_end_rel];
        cursor = r_start + r_end_rel + "</row>".len();

        let weight = parse_weight(row, &mut tables);
        if weight == 0 {
            continue;
        }
        if let Some(bt_id) = parse_backtrace(row, &mut tables) {
            sample_count += 1;
            *bt_weights.entry(bt_id).or_insert(0) += weight;
        }
    }

    let mut self_raw: HashMap<String, u64> = HashMap::new();
    let mut incl_raw: HashMap<String, u64> = HashMap::new();
    let mut edge_raw: HashMap<(String, String), u64> = HashMap::new();
    let mut leaf_addrs: HashMap<u64, u64> = HashMap::new();
    let mut total_ns = 0_u64;

    for (&bt_id, &w) in &bt_weights {
        let Some(fids) = tables.backtraces.get(&bt_id) else {
            continue;
        };
        if fids.is_empty() {
            continue;
        }
        total_ns = total_ns.saturating_add(w);
        *leaf_addrs.entry(fids[0]).or_insert(0) += w;
        if let Some(f0) = tables.frames.get(&fids[0]) {
            *self_raw.entry(f0.name.clone()).or_insert(0) += w;
            if fids.len() > 1
                && let Some(f1) = tables.frames.get(&fids[1])
            {
                *edge_raw
                    .entry((f1.name.clone(), f0.name.clone()))
                    .or_insert(0) += w;
            }
        }
        let mut seen = HashSet::new();
        for &fid in fids {
            if let Some(fr) = tables.frames.get(&fid)
                && seen.insert(fr.name.clone())
            {
                *incl_raw.entry(fr.name.clone()).or_insert(0) += w;
            }
        }
    }

    let mut unique_names: Vec<String> = incl_raw.keys().cloned().collect();
    unique_names.sort();
    let dem = demangle_batch(&unique_names);

    let mut leaf_symbols: Vec<SymbolStat> = incl_raw
        .into_iter()
        .map(|(raw, incl)| {
            let self_ns = self_raw.get(&raw).copied().unwrap_or(0);
            let demangled = dem.get(&raw).cloned().unwrap_or_else(|| raw.clone());
            SymbolStat {
                demangled,
                self_ns,
                incl_ns: incl,
            }
        })
        .collect();
    leaf_symbols
        .sort_by(|a, b| b.self_ns.cmp(&a.self_ns).then(b.incl_ns.cmp(&a.incl_ns)));

    let mut edges: Vec<(String, String, u64)> = edge_raw
        .into_iter()
        .map(|((caller, callee), w)| {
            (
                dem.get(&caller).cloned().unwrap_or(caller),
                dem.get(&callee).cloned().unwrap_or(callee),
                w,
            )
        })
        .collect();
    edges.sort_by_key(|a| std::cmp::Reverse(a.2));

    TraceSummary {
        total_ns,
        sample_count,
        leaf_symbols,
        edges,
        leaf_addrs,
        tables,
    }
}

/// Resolves a `u64` XML element with `id`/`ref` caching inside a `<row>`.
fn resolve_elem_u64(row: &str, tag: &str, cache: &mut HashMap<u64, u64>) -> Option<u64> {
    let needle = format!("<{tag}");
    let pos = row.find(&needle)?;
    let sub = &row[pos..];
    let gt = sub.find('>')?;
    let open = &sub[..=gt];
    if open.ends_with("/>") {
        let r = extract_attr_u64(open, "ref")?;
        return cache.get(&r).copied();
    }
    let v = extract_tag_text(sub, tag)?.parse::<u64>().ok()?;
    if let Some(id) = extract_attr_u64(open, "id") {
        cache.insert(id, v);
    }
    Some(v)
}

/// Resolves an `f64` XML element with `id`/`ref` caching inside a `<row>`.
fn resolve_elem_f64(row: &str, tag: &str, cache: &mut HashMap<u64, f64>) -> Option<f64> {
    let needle = format!("<{tag}");
    let pos = row.find(&needle)?;
    let sub = &row[pos..];
    let gt = sub.find('>')?;
    let open = &sub[..=gt];
    if open.ends_with("/>") {
        let r = extract_attr_u64(open, "ref")?;
        return cache.get(&r).copied();
    }
    let v = extract_tag_text(sub, tag)?.parse::<f64>().ok()?;
    if let Some(id) = extract_attr_u64(open, "id") {
        cache.insert(id, v);
    }
    Some(v)
}

/// Resolves a string XML element with `id`/`ref` caching inside a `<row>`.
fn resolve_elem_str(
    row: &str,
    tag: &str,
    cache: &mut HashMap<u64, String>,
) -> Option<String> {
    let needle = format!("<{tag}");
    let pos = row.find(&needle)?;
    let sub = &row[pos..];
    let gt = sub.find('>')?;
    let open = &sub[..=gt];
    if open.ends_with("/>") {
        let r = extract_attr_u64(open, "ref")?;
        return cache.get(&r).cloned();
    }
    let v = extract_tag_text(sub, tag)?;
    if let Some(id) = extract_attr_u64(open, "id") {
        cache.insert(id, v.clone());
    }
    Some(v)
}

/// Parses `MetricAggregationForProcess` XML, preferring precise-bucket rows when present.
pub(crate) fn parse_counters_xml(xml: &str) -> HardwareCounters {
    let mut u64_cache: HashMap<u64, u64> = HashMap::new();
    let mut f64_cache: HashMap<u64, f64> = HashMap::new();
    let mut str_cache: HashMap<u64, String> = HashMap::new();
    let mut bool_cache: HashMap<u64, u64> = HashMap::new();

    let mut precise = HardwareCounters::default();
    let mut fallback = HardwareCounters::default();
    let mut cursor = 0usize;

    while let Some(rel) = xml[cursor..].find("<row>") {
        let r_start = cursor + rel + "<row>".len();
        let Some(r_end_rel) = xml[r_start..].find("</row>") else {
            break;
        };
        let row = &xml[r_start..r_start + r_end_rel];
        cursor = r_start + r_end_rel + "</row>".len();

        let Some(metric) = resolve_elem_str(row, "string", &mut str_cache) else {
            continue;
        };
        let iv = resolve_elem_u64(row, "uint64", &mut u64_cache).unwrap_or(0);
        let dv = resolve_elem_f64(row, "fixed-decimal", &mut f64_cache).unwrap_or(0.0);
        let is_prec = resolve_elem_u64(row, "boolean", &mut bool_cache).unwrap_or(0) == 1;
        let dst = if is_prec { &mut precise } else { &mut fallback };
        match metric.as_str() {
            "cycle" => {
                dst.total_cycles = dst.total_cycles.saturating_add(iv);
                if is_prec {
                    dst.precise_samples += 1;
                }
            }
            "useful" => dst.useful += dv,
            "discarded" => dst.discarded += dv,
            "delivery" => dst.delivery += dv,
            "processing" => dst.processing += dv,
            _ => {}
        }
    }

    if precise.total_cycles > 0 {
        precise
    } else {
        fallback
    }
}

/// Extracts either the `ref` or `id` attribute of `<tag ...>` for opaque identity matching.
fn resolve_elem_attr_ref_or_id(row: &str, tag: &str) -> Option<u64> {
    let needle = format!("<{tag}");
    let pos = row.find(&needle)?;
    let sub = &row[pos..];
    let gt = sub.find('>')?;
    let open = &sub[..=gt];
    extract_attr_u64(open, "ref").or_else(|| extract_attr_u64(open, "id"))
}

/// Parses `ProcessCPUUsage` XML into average and peak CPU utilization `[%]`.
pub(crate) fn parse_cpu_usage_xml(xml: &str) -> Option<CpuUsageStats> {
    let mut cache: HashMap<u64, f64> = HashMap::new();
    let mut sum = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut buckets = 0usize;
    let mut cursor = 0usize;
    while let Some(rel) = xml[cursor..].find("<row>") {
        let r_start = cursor + rel + "<row>".len();
        let Some(r_end_rel) = xml[r_start..].find("</row>") else {
            break;
        };
        let row = &xml[r_start..r_start + r_end_rel];
        cursor = r_start + r_end_rel + "</row>".len();
        if let Some(pct) = resolve_elem_f64(row, "system-cpu-percent", &mut cache)
            && pct.is_finite()
        {
            sum += pct;
            if pct > peak {
                peak = pct;
            }
            buckets += 1;
        }
    }
    if buckets == 0 {
        None
    } else {
        Some(CpuUsageStats {
            avg_pct: sum / atome_kernel::cast::usize_to_f64(buckets),
            peak_pct: peak,
            buckets,
        })
    }
}

/// Parses `CoreTypeByProcess` XML (`[p_ns, e_ns]` pairs) into cumulative P/E-core residency `[ns]`.
pub(crate) fn parse_core_type_xml(xml: &str) -> Option<CoreTypeStats> {
    let mut cache: HashMap<u64, String> = HashMap::new();
    let mut p_ns = 0_u64;
    let mut e_ns = 0_u64;
    let mut count = 0usize;
    let mut cursor = 0usize;
    while let Some(rel) = xml[cursor..].find("<row>") {
        let r_start = cursor + rel + "<row>".len();
        let Some(r_end_rel) = xml[r_start..].find("</row>") else {
            break;
        };
        let row = &xml[r_start..r_start + r_end_rel];
        cursor = r_start + r_end_rel + "</row>".len();
        let Some(arr) = resolve_elem_str(row, "uint64-array", &mut cache) else {
            continue;
        };
        let mut it = arr.split_whitespace();
        if let (Some(p), Some(e)) = (
            it.next().and_then(|s| s.parse::<u64>().ok()),
            it.next().and_then(|s| s.parse::<u64>().ok()),
        ) {
            p_ns = p_ns.saturating_add(p);
            e_ns = e_ns.saturating_add(e);
            count += 1;
        }
    }
    if count == 0 || (p_ns == 0 && e_ns == 0) {
        None
    } else {
        Some(CoreTypeStats { p_ns, e_ns })
    }
}

/// Parses `kdebug` PMU XML into cumulative delta cycles and instructions across consecutive running samples.
pub(crate) fn parse_pmc_ipc_xml(xml: &str) -> Option<PmcIpcStats> {
    let mut time_cache: HashMap<u64, u64> = HashMap::new();
    let mut core_cache: HashMap<u64, u64> = HashMap::new();
    let mut state_cache: HashMap<u64, String> = HashMap::new();
    let mut pmc_cache: HashMap<u64, String> = HashMap::new();
    let mut prev: HashMap<(u64, u64), (u64, u64, u64)> = HashMap::new();
    let mut total_cyc = 0_u64;
    let mut total_inst = 0_u64;
    let mut ticks = 0usize;
    let mut cursor = 0usize;

    while let Some(rel) = xml[cursor..].find("<row>") {
        let r_start = cursor + rel + "<row>".len();
        let Some(r_end_rel) = xml[r_start..].find("</row>") else {
            break;
        };
        let row = &xml[r_start..r_start + r_end_rel];
        cursor = r_start + r_end_rel + "</row>".len();

        let Some(t_ns) = resolve_elem_u64(row, "sample-time", &mut time_cache) else {
            continue;
        };
        let Some(tid) = resolve_elem_attr_ref_or_id(row, "thread") else {
            continue;
        };
        let Some(cid) = resolve_elem_u64(row, "core", &mut core_cache) else {
            continue;
        };
        let state = resolve_elem_str(row, "thread-state", &mut state_cache);
        let Some(pmc) = resolve_elem_str(row, "pmc-events", &mut pmc_cache) else {
            continue;
        };
        if state.as_deref() != Some("Running") {
            continue;
        }
        let mut it = pmc.split_whitespace();
        let (Some(cyc), Some(inst)) = (
            it.next().and_then(|s| s.parse::<u64>().ok()),
            it.next().and_then(|s| s.parse::<u64>().ok()),
        ) else {
            continue;
        };
        let entry = prev.entry((tid, cid)).or_insert((t_ns, cyc, inst));
        let dt = t_ns.saturating_sub(entry.0);
        // Guard against missed ticks (> 1.5 ms) and counter wraps across thread migrations.
        if dt > 0 && dt <= 1_500_000 && cyc >= entry.1 && inst >= entry.2 {
            total_cyc = total_cyc.saturating_add(cyc - entry.1);
            total_inst = total_inst.saturating_add(inst - entry.2);
            ticks += 1;
        }
        *entry = (t_ns, cyc, inst);
    }

    if ticks == 0 || total_cyc == 0 {
        None
    } else {
        Some(PmcIpcStats {
            cycles: total_cyc,
            instructions: total_inst,
            ticks,
        })
    }
}

/// Parses `CountingModeSamples` stall XML into descending weight-sorted `(remark, symbol, weight_ns)` stats.
pub(crate) fn parse_stalls_xml(xml: &str) -> Vec<StallStat> {
    let mut tables = TraceTables::default();
    let mut event_cache: HashMap<u64, String> = HashMap::new();
    let mut agg: HashMap<(String, String), u64> = HashMap::new();
    let mut raw_names: HashSet<String> = HashSet::new();
    let mut cursor = 0usize;

    while let Some(rel) = xml[cursor..].find("<row>") {
        let r_start = cursor + rel + "<row>".len();
        let Some(r_end_rel) = xml[r_start..].find("</row>") else {
            break;
        };
        let row = &xml[r_start..r_start + r_end_rel];
        cursor = r_start + r_end_rel + "</row>".len();

        let Some(remark) = resolve_elem_str(row, "event", &mut event_cache) else {
            continue;
        };
        let w = parse_weight(row, &mut tables);
        let Some(bt_id) = parse_backtrace(row, &mut tables) else {
            continue;
        };
        let Some(fids) = tables.backtraces.get(&bt_id) else {
            continue;
        };
        let Some(f0) = fids.first().and_then(|fid| tables.frames.get(fid)) else {
            continue;
        };
        raw_names.insert(f0.name.clone());
        *agg.entry((remark, f0.name.clone())).or_insert(0) += w;
    }

    let mut unique: Vec<String> = raw_names.into_iter().collect();
    unique.sort();
    let dem = demangle_batch(&unique);
    let mut stats: Vec<StallStat> = agg
        .into_iter()
        .map(|((remark, raw), weight_ns)| StallStat {
            remark,
            symbol: dem.get(&raw).cloned().unwrap_or(raw),
            weight_ns,
        })
        .collect();
    stats.sort_by_key(|s| std::cmp::Reverse(s.weight_ns));
    stats
}

/// Symbolicates up to the top 160 hottest leaf frame addresses for `binary_path` via `atos`.
fn resolve_atos_lines(summary: &TraceSummary, binary_path: &Path) -> Vec<(String, u64)> {
    let bin_name = binary_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("atome-cli");

    let mut sorted_addrs: Vec<(u64, u64)> =
        summary.leaf_addrs.iter().map(|(&k, &v)| (k, v)).collect();
    sorted_addrs.sort_by_key(|a| std::cmp::Reverse(a.1));

    let mut by_load: HashMap<String, Vec<(String, u64)>> = HashMap::new();
    for (fid, w) in sorted_addrs.into_iter().take(160) {
        let Some(fr) = summary.tables.frames.get(&fid) else {
            continue;
        };
        let Some(bid) = fr.binary_id else {
            continue;
        };
        let Some(bin) = summary.tables.binaries.get(&bid) else {
            continue;
        };
        if !bin.name.contains(bin_name) || bin.load_addr.is_empty() || fr.addr.is_empty()
        {
            continue;
        }
        by_load
            .entry(bin.load_addr.clone())
            .or_default()
            .push((fr.addr.clone(), w));
    }

    let mut loc_ns: HashMap<String, u64> = HashMap::new();
    for (load_addr, items) in by_load {
        let mut cmd = Command::new("atos");
        cmd.arg("-o").arg(binary_path).arg("-l").arg(&load_addr);
        for (addr, _) in &items {
            cmd.arg(addr);
        }
        let Ok(out) = cmd.output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        for ((_, w), line) in items.iter().zip(text.lines()) {
            let clean = line.trim();
            if !clean.is_empty() {
                *loc_ns.entry(clean.to_string()).or_insert(0) += *w;
            }
        }
    }
    let mut ranked: Vec<(String, u64)> = loc_ns.into_iter().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
    ranked
}

/// Truncates `s` to at most `max_chars` Unicode scalar values for table alignment.
fn trunc_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Prints optional PMU top-down, CPU load, P/E-core affinity, IPC, and stall sections.
fn print_extra_metrics(extra: &ExtraTraceMetrics, total_f: f64, top_n: usize) {
    if let Some(c) = &extra.counters {
        let slots = (c.useful + c.discarded + c.delivery + c.processing).max(1.0e-12);
        println!(
            "\nHardware Pipeline Top-Down (Apple PMU, cycles={}, precise_buckets={}):",
            c.total_cycles, c.precise_samples
        );
        println!(
            "  useful (retiring)        : {:5.1}%",
            100.0 * c.useful / slots
        );
        println!(
            "  discarded (flushes/br)   : {:5.1}%",
            100.0 * c.discarded / slots
        );
        println!(
            "  delivery (frontend)      : {:5.1}%",
            100.0 * c.delivery / slots
        );
        println!(
            "  processing (backend/mem) : {:5.1}%",
            100.0 * c.processing / slots
        );
    }
    if let Some(cpu) = &extra.cpu_usage {
        println!(
            "\nCPU Load (ProcessCPUUsage): avg={:.1}% peak={:.1}% ({} buckets)",
            cpu.avg_pct, cpu.peak_pct, cpu.buckets
        );
    }
    if let Some(ct) = &extra.core_type {
        let tot = u64_to_f64(ct.p_ns.saturating_add(ct.e_ns)).max(1.0);
        let p_pct = 100.0 * u64_to_f64(ct.p_ns) / tot;
        let e_pct = 100.0 * u64_to_f64(ct.e_ns) / tot;
        println!(
            "Core Affinity (CoreTypeByProcess): P-core={p_pct:.1}% E-core={e_pct:.1}% (total_core_ms={:.1})",
            tot * 1.0e-6
        );
    }
    if let Some(ipc) = &extra.ipc {
        let ratio = u64_to_f64(ipc.instructions) / u64_to_f64(ipc.cycles.max(1));
        println!(
            "Hardware IPC (kdebug PMU): IPC={ratio:.2} (instructions={}, cycles={}, ticks={})",
            ipc.instructions, ipc.cycles, ipc.ticks
        );
    }
    if !extra.stalls.is_empty() {
        println!("\nTop Hardware Stall Hotspots (CountingModeSamples):");
        for st in extra.stalls.iter().take(top_n.min(12)) {
            let ms = u64_to_f64(st.weight_ns) * 1.0e-6;
            let p = 100.0 * u64_to_f64(st.weight_ns) / total_f;
            let rem = trunc_chars(&st.remark, 26);
            let sym = trunc_chars(&st.symbol, 58);
            println!("  {ms:>7.2} ms ({p:>4.1}%)  [{rem:<26}]  {sym}");
        }
    }
}

/// Prints the full `xctrace` summary report and optional `atos` source-line hotspots.
fn print_trace_report(
    summary: &TraceSummary,
    extra: &ExtraTraceMetrics,
    binary_path: Option<&Path>,
    top_n: usize,
    show_lines: bool,
) {
    let total_ms = u64_to_f64(summary.total_ns) * 1.0e-6;
    let total_f = u64_to_f64(summary.total_ns).max(1.0);
    println!(
        "xctrace Time Profile Summary: samples={}, total_sampled_ms={total_ms:.2}",
        summary.sample_count
    );
    print_extra_metrics(extra, total_f, top_n);

    println!("\nTop Functions (sorted by Self time):");
    println!(
        "{:>8} {:>7} {:>9} {:>7}   symbol",
        "self_ms", "self_%", "incl_ms", "incl_%"
    );
    println!("{}", "-".repeat(96));
    for st in summary.leaf_symbols.iter().take(top_n) {
        if st.self_ns == 0 && st.incl_ns == 0 {
            continue;
        }
        let s_ms = u64_to_f64(st.self_ns) * 1.0e-6;
        let i_ms = u64_to_f64(st.incl_ns) * 1.0e-6;
        let s_p = 100.0 * u64_to_f64(st.self_ns) / total_f;
        let i_p = 100.0 * u64_to_f64(st.incl_ns) / total_f;
        let name = trunc_chars(&st.demangled, 86);
        println!("{s_ms:>8.2} {s_p:>6.1}% {i_ms:>9.2} {i_p:>6.1}%   {name}");
    }

    println!("\nTop Caller -> Leaf Edges:");
    for (caller, callee, w) in summary.edges.iter().take(top_n.min(12)) {
        let ms = u64_to_f64(*w) * 1.0e-6;
        let p = 100.0 * u64_to_f64(*w) / total_f;
        let c1 = trunc_chars(caller, 42);
        let c2 = trunc_chars(callee, 42);
        println!("  {ms:>7.2} ms ({p:>4.1}%)  {c1} -> {c2}");
    }

    if show_lines && let Some(bin) = binary_path {
        let lines = resolve_atos_lines(summary, bin);
        if !lines.is_empty() {
            println!("\nTop Source-Line Hotspots (atos):");
            for (loc, w) in lines.into_iter().take(top_n) {
                let ms = u64_to_f64(w) * 1.0e-6;
                let p = 100.0 * u64_to_f64(w) / total_f;
                println!("  {ms:>7.2} ms ({p:>4.1}%)  {loc}");
            }
        }
    }
}

/// Reads and parses an optional XML export file, returning `Ok(None)` if absent or whitespace-only.
fn load_optional_xml<T>(
    path: Option<&Path>,
    parse: impl FnOnce(&str) -> T,
) -> Result<Option<T>, String> {
    let Some(p) = path else {
        return Ok(None);
    };
    let content =
        fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
    if content.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(parse(&content)))
    }
}

/// Consumes the path argument immediately following `flag` or returns exit code `2`.
fn take_path_arg<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> Result<&'a Path, ExitCode> {
    let Some(p) = args.get(*i + 1) else {
        eprintln!("missing path after {flag}");
        return Err(ExitCode::from(2));
    };
    *i += 1;
    Ok(Path::new(p))
}

/// CLI entrypoint for `atome-cli profile analyze-xctrace <time_profile.xml> [options]`.
pub(crate) fn dispatch_analyze_xctrace(args: &[String]) -> ExitCode {
    let Some(xml_path) = args.get(3).filter(|s| !s.starts_with('-')) else {
        eprintln!(
            "usage: atome-cli profile analyze-xctrace <time_profile.xml> [--counters <metrics.xml>] [--cpu-usage <cpu.xml>] [--core-type <core.xml>] [--pmc <pmc.xml>] [--stalls <stalls.xml>] [--binary <bin>] [--top N] [--lines]"
        );
        return ExitCode::from(2);
    };
    let mut counters_path: Option<&Path> = None;
    let mut cpu_usage_path: Option<&Path> = None;
    let mut core_type_path: Option<&Path> = None;
    let mut pmc_path: Option<&Path> = None;
    let mut stalls_path: Option<&Path> = None;
    let mut binary_path: Option<&Path> = None;
    let mut top_n = 25usize;
    let mut show_lines = false;

    let mut i = 4usize;
    while i < args.len() {
        let res = match args[i].as_str() {
            "--counters" => {
                take_path_arg(args, &mut i, "--counters").map(|p| counters_path = Some(p))
            }
            "--cpu-usage" => take_path_arg(args, &mut i, "--cpu-usage")
                .map(|p| cpu_usage_path = Some(p)),
            "--core-type" => take_path_arg(args, &mut i, "--core-type")
                .map(|p| core_type_path = Some(p)),
            "--pmc" => take_path_arg(args, &mut i, "--pmc").map(|p| pmc_path = Some(p)),
            "--stalls" => {
                take_path_arg(args, &mut i, "--stalls").map(|p| stalls_path = Some(p))
            }
            "--binary" => {
                take_path_arg(args, &mut i, "--binary").map(|p| binary_path = Some(p))
            }
            "--top" => {
                let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok())
                else {
                    eprintln!("missing integer after --top");
                    return ExitCode::from(2);
                };
                top_n = n.max(1);
                i += 1;
                Ok(())
            }
            "--lines" => {
                show_lines = true;
                Ok(())
            }
            other => {
                eprintln!("unknown analyze-xctrace flag '{other}'");
                Err(ExitCode::from(2))
            }
        };
        if let Err(code) = res {
            return code;
        }
        i += 1;
    }

    let xml = match fs::read_to_string(xml_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("read {xml_path}: {e}");
            return ExitCode::from(1);
        }
    };
    let summary = parse_time_profile_xml(&xml);
    let extra = match (
        load_optional_xml(counters_path, parse_counters_xml),
        load_optional_xml(cpu_usage_path, parse_cpu_usage_xml),
        load_optional_xml(core_type_path, parse_core_type_xml),
        load_optional_xml(pmc_path, parse_pmc_ipc_xml),
        load_optional_xml(stalls_path, parse_stalls_xml),
    ) {
        (Ok(c), Ok(cpu), Ok(ct), Ok(ipc), Ok(st)) => ExtraTraceMetrics {
            counters: c,
            cpu_usage: cpu.flatten(),
            core_type: ct.flatten(),
            ipc: ipc.flatten(),
            stalls: st.unwrap_or_default(),
        },
        (a, b, c, d, e) => {
            for err in [a.err(), b.err(), c.err(), d.err(), e.err()]
                .into_iter()
                .flatten()
            {
                eprintln!("{err}");
            }
            return ExitCode::from(1);
        }
    };
    print_trace_report(&summary, &extra, binary_path, top_n, show_lines);
    ExitCode::SUCCESS
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_xctrace_time_profile_and_counters_xml() {
        let tp = r#"<?xml version="1.0"?>
<trace-query-result><node>
<row><weight id="9">1000000</weight><tagged-backtrace id="10"><frame id="11" name="leaf_fn" addr="0x1010"><binary id="12" name="atome-cli" load-addr="0x1000"/></frame><frame id="13" name="caller_fn" addr="0x1020"><binary ref="12"/></frame></tagged-backtrace></row>
<row><weight ref="9"/><tagged-backtrace ref="10"/></row>
</node></trace-query-result>"#;
        let sum = parse_time_profile_xml(tp);
        assert_eq!(sum.sample_count, 2);
        assert_eq!(sum.tables.binaries.len(), 1);
        assert_eq!(sum.total_ns, 2_000_000);
        assert_eq!(sum.leaf_symbols[0].demangled, "leaf_fn");
        assert_eq!(sum.leaf_symbols[0].self_ns, 2_000_000);

        let cnt = r#"<?xml version="1.0"?>
<trace-query-result><node>
<row><uint64 id="1">1000</uint64><fixed-decimal id="2">0.0</fixed-decimal><string id="3">cycle</string><boolean id="4">1</boolean></row>
<row><uint64 id="5">0</uint64><fixed-decimal id="6">0.50</fixed-decimal><string id="7">useful</string><boolean ref="4"/></row>
<row><uint64 ref="5"/><fixed-decimal id="8">0.10</fixed-decimal><string id="9">discarded</string><boolean ref="4"/></row>
<row><uint64 ref="5"/><fixed-decimal id="10">0.20</fixed-decimal><string id="11">delivery</string><boolean ref="4"/></row>
<row><uint64 ref="5"/><fixed-decimal id="12">0.20</fixed-decimal><string id="13">processing</string><boolean ref="4"/></row>
</node></trace-query-result>"#;
        let hw = parse_counters_xml(cnt);
        assert_eq!(hw.total_cycles, 1000);
        assert_eq!(hw.precise_samples, 1);
        assert!((hw.useful - 0.50).abs() < 1e-12);
        assert!((hw.processing - 0.20).abs() < 1e-12);

        let cpu_xml = r#"<?xml version="1.0"?><trace-query-result><node>
<row><system-cpu-percent id="1">100.0</system-cpu-percent></row>
<row><system-cpu-percent ref="1"/></row>
<row><system-cpu-percent id="2">200.0</system-cpu-percent></row>
</node></trace-query-result>"#;
        let cpu = parse_cpu_usage_xml(cpu_xml).expect("cpu usage");
        assert_eq!(cpu.buckets, 3);
        assert!((cpu.peak_pct - 200.0).abs() < 1e-12);

        let core_xml = r#"<?xml version="1.0"?><trace-query-result><node>
<row><uint64-array id="1">900000 100000</uint64-array></row>
</node></trace-query-result>"#;
        let ct = parse_core_type_xml(core_xml).expect("core type");
        assert_eq!((ct.p_ns, ct.e_ns), (900_000, 100_000));

        let pmc_xml = r#"<?xml version="1.0"?><trace-query-result><node>
<row><sample-time id="1">1000000</sample-time><thread id="2"/><core id="3">5</core><thread-state id="4">Running</thread-state><pmc-events id="5">1000 2500 0</pmc-events></row>
<row><sample-time id="6">2000000</sample-time><thread ref="2"/><core ref="3"/><thread-state ref="4"/><pmc-events id="7">3000 6500 0</pmc-events></row>
</node></trace-query-result>"#;
        let ipc = parse_pmc_ipc_xml(pmc_xml).expect("pmc ipc");
        assert_eq!((ipc.cycles, ipc.instructions, ipc.ticks), (2000, 4000, 1));

        let stall_xml = r#"<?xml version="1.0"?><trace-query-result><node>
<row><event id="1">High Processing Bottleneck</event><tagged-backtrace id="2"><frame id="3" name="hot_leaf" addr="0x10"><binary id="4" name="atome-cli" load-addr="0x0"/></frame></tagged-backtrace><weight id="5">1000000</weight></row>
</node></trace-query-result>"#;
        let stalls = parse_stalls_xml(stall_xml);
        assert_eq!(stalls.len(), 1);
        assert_eq!(stalls[0].symbol, "hot_leaf");
        assert_eq!(stalls[0].weight_ns, 1_000_000);
    }

    #[test]
    fn demangle_batch_handles_large_input_without_deadlock() {
        // Exceed the 64 KiB OS pipe buffer so sequential stdin-write-before-stdout-read would deadlock.
        let names: Vec<String> = (0..4_000)
            .map(|i| format!("_ZN10atome_test23very_long_symbol_name_{i:06}Ev"))
            .collect();
        let out = demangle_batch(&names);
        assert_eq!(out.len(), names.len());
    }
}
