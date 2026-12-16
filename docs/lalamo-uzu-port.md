# lalamo/uzu fork scan — Apple ecosystem, thin transfer, one speculation mechanism

Scope: `trymirai/lalamo` (23 forks — converter tooling, **zero own work anywhere**, scan closed in one pass) and the real engine `trymirai/uzu` (3,652★, Rust, Apple-Silicon-only; 200 fork records, 28 compare-scanned, 4 ahead, top-3 examined). Scan time ~1 hour.

## Upstream calibration

uzu is an Apple-Silicon-only engine (macOS 27+, Metal, ANE); models fit unified memory — not our problem class and not our platform. One cultural artifact worth noting: their **KL-divergence-vs-checkpoint-size curves are published per quantization tier** (Mirai-S/M/L) — the quality-price curve as the primary product documentation. The quantization tradeoff presented as a measured curve, not a claim — adopt this presentation form when tensorhive documents any quality-affecting option (routing bias, KV quantization).

## rssaranece94/m4-coder-rs (+21) — heavy Apple-specific engineering

A phased production effort: dual-model co-resident macOS coding assistant (Qwen4 MoE + LFM3 sidecar on the ANE coprocessor), MemoryGovernor wired-memory budgets, NVMe mmap backing, speculation, radix-cache session management. Almost everything is platform-shaped (Metal ICB queues, IOSurface, ANE handoffs). Conceptual transfers:

1. **mmap + `MADV_RANDOM` + application-level HotRowLruCache (256 MiB)** — a hybrid position on the mmap question: use the OS mapper but disable readahead and manage hot rows explicitly. On macOS direct-I/O options are poor, so this is a platform-forced design, not a counterexample to the mmap verdict (ninfer/weaver/infernix all measured on systems with real unbuffered I/O). Noted as the macOS fallback pattern only.
2. **MemoryGovernor with RAII reservations** — every memory consumer holds a guard object; the governor accounts wired memory centrally, with fallback tiers. Yet another independent confirmation (weaver memguard, ninfer ledger, mlc ledger) that centralized memory accounting is non-negotiable infrastructure. Ours is already designed this way.
3. **Dual-model co-residency with a shared governor** — two models' memory managed as one pool. Out of tensorhive's single-model scope, but the pattern matters if a draft model ever shares the card.

## RayBytes/uzu (+6) — best-first speculation trees with online acceptance

The one genuinely portable mechanism in this scan: DFlash2 draft verification organized as a **best-first tree over the candidate lattice, grown by an online acceptance model** — instead of verifying a fixed-width linear chain, the verifier walks a tree ordered by acceptance probability, with Gumbel noise from the target sampler folded in. Tree shape adapts to measured acceptance per position. This is the concrete implementable form of "adaptive speculation" that survived the program's negative-result filter (adaptive *depth* died thrice; adaptive *shape selection* is different — cf. ninfer-05's capy-flash measured-cost drafter selection). Banked for the speculation phase: tree verification over a candidate lattice with acceptance-priced expansion.

## odilf/uzu (+10)

Speculator accept-buffer machinery cleanup (tree proposals, commit-by-buffer) — plumbing, no measurements, noted only.

## Banked value

Low — as expected for an Apple-ecosystem scan: one presentation form (KL-vs-size curves), one speculation mechanism (best-first acceptance-priced trees), confirmations only otherwise. The negative-space signal repeats: no disk-streaming MoE work in this ecosystem either — the problem class remains exclusive to the already-mapped engines.
