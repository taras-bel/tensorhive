# 03 — Exchange rotation: zero-memcpy tier swap

## Source

- exl3 `docs/EXCHANGE_ROTATION.md` (and dacan same doc): measured
  104.90 → 113.44 tok/s decode (+8.1%), 5.26 GB of host memcpy avoided per
  1024 tokens on a capped cache doing continuous exchanges.

## Problem in tensorhive

Every miss expert admission allocates a fresh 109 MB Vec and evictions free
one. Under sustained decode this is continuous 109 MB alloc/free churn —
memory pressure, pagefile activity, fragmentation. Where an evicted expert
should be retained (copy-back), it currently requires a real memcpy.
Rotation eliminates both: buffers recycle by ownership transfer, zero copies.

## Algorithm (exl3 verbatim)

When resident expert X is evicted in favor of incoming expert Y:
- copy path: memcpy(Y_bytes → X_slot_buffer); free Y's temp buffer
- rotation: Y's fresh allocation BECOMES the resident slot; X's old slot
  allocation becomes the scratch buffer for the next read. Only bookkeeping
  swaps.

Constraints from their implementation notes:
- equal-size expert blocks required (Mixtral: uniform per matrix within a
  dtype — gate/up Q2_K ~33 MB, down Q3_K ~43 MB; use per-size-class pools)
- exchange buffers pre-reserved at maximum capacity; growing a live arena
  rejected
- ownership transfer atomic wrt background queries; compute readers and
  transfers must finish before commit — rotation adds no new sync policy

## tensorhive integration points

- `src/tier.rs` `RamExpertCache`: entries currently own `Arc<ExpertWeights>`
  backed by fresh Vecs. Introduce size-classed buffer pools:
  - pool A: 33-34 MB buffers (gate/up copies)
  - pool B: 43-44 MB buffers (down copies)
  - or simpler: single 109 MB expert-triple slots holding all three matrices
- eviction returns slot to free pool; admission takes from free pool;
  direct-read path reads INTO a pool buffer instead of a fresh Vec
- side benefit: allocation churn disappears entirely at steady state

## Interaction with pressure eviction

Pressure eviction must actually release memory to the OS — so pool adapts:
under pressure, freed slots are decommitted rather than retained. On Windows
VirtualAlloc with MEM_RESET_DECOMMIT or plain free when pool over target.
The pool target itself follows the same 5/8 GiB free-RAM floors already in
`pressure_evict`.

## Validation

- bit-identical outputs (pure bookkeeping change)
- telemetry: memcpy_bytes_avoided counter per session
- measure decode on long runs where RAM tier churns: expect +5-8%
- measure memory behavior: fewer pagefile spikes, steadier avail RAM

## Effort

Hours. Contained in tier.rs.
