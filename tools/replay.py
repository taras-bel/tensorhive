#!/usr/bin/env python3
"""Trace-driven cache-policy replay harness v2 — drives the reference
policy library lifted from MoE-Infinity's cache_simulator (their measured
research program, Apache-style research artifact; see docs/open-search-port/02).

We reuse their exact policy implementations so hit rates are comparable
with the published studies, and replay them on OUR traces: dolphin-mixtral
8x22b decode/prefill streams recorded by TENSORHIVE_ROUTE_LOG2.

Usage:
  python tools/replay.py trace.txt [--sizes 112,224,448] [--stats]
"""
import sys, os, math, collections

# reference policy library (in-repo copy at moeinf/)
SIM = os.path.join(os.path.dirname(__file__), "..", "moeinf", "benchmarks", "cache_simulator")
sys.path.insert(0, os.path.abspath(SIM))
import policies as P  # noqa: E402

N_LAYER = 56
N_EXPERT = 8
TOPK = 2
PRIOR = TOPK / N_EXPERT  # 0.25 — much higher than their 16-128-expert models

def load(path):
    """trace v2 (mode-tagged) or legacy v1 -> list of (mode, pos, layer, [experts])."""
    events = []
    v2 = False
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#thtr2"):
            v2 = True
            continue
        if line.startswith("#"):
            continue
        p = line.split()
        if v2 or p[0] in ("P", "D"):
            events.append((p[0], int(p[1]), int(p[2]), [int(x) for x in p[3].split(",")]))
        else:
            events.append(("D", int(p[0]), int(p[1]), [int(x) for x in p[2].split(",")]))
    return events

def flatten(events):
    """events -> flat access sequence of (layer, expert) keys, in stream order."""
    out = []
    for mode, pos, layer, experts in events:
        for e in experts:
            out.append((layer, e))
    return out

def stats(events, label):
    freq = collections.Counter()
    layers = collections.defaultdict(collections.Counter)
    for mode, pos, layer, experts in events:
        for e in experts:
            freq[(layer, e)] += 1
            layers[layer][e] += 1
    total = sum(freq.values())
    counts = sorted(freq.values(), reverse=True)
    print(f"[{label}] events {total}  distinct keys {len(freq)}")
    cum, cover = 0, []
    for i, c in enumerate(counts, 1):
        cum += c
        if i in (56, 112, 168, 224, 280, 336, 392, 448):
            cover.append((i, 100.0 * cum / total))
    print("  mass coverage: " + " ".join(f"top{n}={c:.0f}%" for n, c in cover))
    ents = []
    for l in sorted(layers):
        tot = sum(layers[l].values())
        h = -sum((c / tot) * math.log(c / tot + 1e-12) for c in layers[l].values())
        ents.append(math.exp(h))
    if ents:
        print(f"  per-layer exp(H): mean {sum(ents)/len(ents):.2f}  min {min(ents):.2f}  max {max(ents):.2f}")
    # temporal locality on consecutive tokens
    by_tok = collections.defaultdict(dict)
    for mode, pos, layer, experts in events:
        by_tok[pos][layer] = set(experts)
    same = tot_pairs = 0
    poss = sorted(by_tok)
    for a, b in zip(poss, poss[1:]):
        for l in by_tok[a]:
            if l in by_tok[b]:
                for e in by_tok[a][l]:
                    tot_pairs += 1
                    if e in by_tok[b][l]:
                        same += 1
    if tot_pairs:
        print(f"  P(same expert next token|same layer) = {same/tot_pairs:.3f}  (baseline {1/N_EXPERT:.3f})")

def registry(cap):
    """Policy zoo at one capacity. Construction args follow the reference
    studies; prior is scaled to our 8-expert layers."""
    return [
        ("LRU", lambda: P.LRUPolicy(cap)),
        ("LFU", lambda: P.LFUPolicy(cap)),
        ("LFU-K(windowed)", lambda: P.LFUKPolicy(cap)),
        ("ModelTracing(global freq)", lambda: P.ModelTracingPolicy(cap)),
        ("LHU(hobbit)", lambda: P.LHUPolicy(cap)),
        ("ARC", lambda: P.ARCPolicy(cap)),
        ("S3-FIFO", lambda: P.S3FIFOPolicy(cap)),
        ("SIEVE", lambda: P.SIEVEPolicy(cap)),
        ("W-TinyLFU", lambda: P.WTinyLFUPolicy(cap)),
        ("LayerLRU(per-layer)", lambda: P.LayerLRUPolicy(cap)),
        ("LCNU", lambda: P.LayerCycleNextUsePolicy(cap, prior=PRIOR, num_layers=N_LAYER)),
        ("LCNU no-cycle (ablation)", lambda: P.LayerCycleNextUsePolicy(
            cap, prior=PRIOR, num_layers=N_LAYER, cycle_aware=False)),
    ]

def run(label, accesses, cap):
    rows = []
    for name, mk in registry(cap):
        pol = mk()
        if hasattr(pol, "bind_trace"):
            pol.bind_trace(accesses)
        for k in accesses:
            pol.on_access(k)
        t = pol.hits + pol.misses
        rows.append((name, pol.hits / t if t else 0.0))
    rows.sort(key=lambda r: -r[1])
    print(f"  --- {label}, cap {cap} ---")
    for name, r in rows:
        print(f"  {name:30} {100*r:5.1f}%")
    return rows

def belady_ub(accesses, cap):
    """Belady optimal upper bound for the sequence."""
    future = collections.defaultdict(collections.deque)
    for i, k in enumerate(accesses):
        future[k].append(i)
    cache = {}
    hits = 0
    for i, k in enumerate(accesses):
        q = future[k]
        while q and q[0] <= i:
            q.popleft()
        nxt = q[0] if q else float("inf")
        if k in cache:
            hits += 1
            cache[k] = nxt
        else:
            if len(cache) >= cap and cache:
                victim = max(cache, key=lambda kk: cache[kk])
                del cache[victim]
            if cap > 0:
                cache[k] = nxt
    return hits / len(accesses) if accesses else 0.0

def static_oracle_ub(events, cap):
    """Best possible STATIC placement: top-cap frequency keys always resident."""
    freq = collections.Counter()
    acc = flatten(events)
    for k in acc:
        freq[k] += 1
    resident = set(k for k, _ in freq.most_common(cap))
    hits = sum(1 for k in acc if k in resident)
    return hits / len(acc) if acc else 0.0

# Measured machine constants (cpuprobe/diskprobe runs, 2026-07; see
# AGENTS.md and docs/open-search-port/01). Update as measurements improve.
EXPERT_BYTES = 109e6          # Q2_K expert triple, bytes
VISITS_PER_TOKEN = 112        # 56 layers x top-2
DISK_GBS = 13.4               # overlapped unbuffered, real aged model file (t2+, any depth)
PCIE_GBS = 25.0               # effective H2D upload bandwidth
CPU_TEAM_GBS = 36.0           # contended CPU-lane weight streaming
OVERHEAD_MS_PER_LAYER = 12.0  # measured fixed floor (AGENTS.md: 10-18ms)

def cost_model(hit_rate, label=""):
    """hit_rate -> estimated decode tok/s for disk-bound traffic.

    bytes/token = (1-hit) * visits * expert_bytes. Miss bytes arrive at
    min(disk, pcie) when served by upload; the CPU-lane alternative serves
    RAM-resident misses at cpu-team bandwidth. The fixed per-layer floor
    (kernel launches, attention, router) caps everything at ~1.4 tok/s
    even with infinite bandwidth -- decomposing that floor is its own
    work item.
    """
    miss_frac = 1.0 - hit_rate
    bytes_tok = miss_frac * VISITS_PER_TOKEN * EXPERT_BYTES
    disk_s = bytes_tok / (DISK_GBS * 1e9)
    overhead_s = N_LAYER * OVERHEAD_MS_PER_LAYER / 1000.0
    total = disk_s + overhead_s
    toks = 1.0 / total if total else 0.0
    print(f"  cost-model{label}: hit {100*hit_rate:.0f}% -> {bytes_tok/1e9:.2f} GB/tok traffic, "
          f"~{toks:.2f} tok/s (disk {disk_s*1000:.0f}ms + overhead {overhead_s*1000:.0f}ms)")
    return toks

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "route_log.txt"
    events = load(path)
    if not events:
        print("empty trace")
        return
    pre = [e for e in events if e[0] == "P"]
    dec = [e for e in events if e[0] == "D"]
    print(f"trace: {len(events)} pass-layer events ({len(pre)} prefill, {len(dec)} decode)")
    if "--stats" in sys.argv or "--sizes" not in sys.argv:
        if pre:
            stats(pre, "prefill")
        stats(dec if dec else events, "decode" if dec else "all")
    sizes = [int(x) for x in
             (sys.argv[sys.argv.index("--sizes") + 1].split(",") if "--sizes" in sys.argv
              else "112,224,336".split(","))]
    dec_acc = flatten(dec if dec else events)
    ws = N_LAYER * TOPK
    for cap in sizes:
        print(f"capacity {cap} slots = {cap/ws:.2f}x cyclic working set ({ws})")
        rows = run("decode-only", dec_acc, cap)
        print(f"  {'Belady UB':30} {100*belady_ub(dec_acc, cap):5.1f}%")
        print(f"  {'StaticOracle UB':30} {100*static_oracle_ub(dec if dec else events, cap):5.1f}%")
        best_online = max((r for n, r in rows if "Belady" not in n), default=0.0)
        cost_model(best_online, f" best-online@{cap}")
        cost_model(min(0.99, rows[0][1] + 0.15), f" +kNN-warming@{cap} (speculative)")
        if pre:
            mixed = flatten(events)
            rows = run("mixed stream (prefill pollutes)", mixed, cap)

if __name__ == "__main__":
    main()
