# Independent correctness-gate verifier for the MoE renorm fix.
# Zero shared code with the Rust implementation: reads raw f32 vectors
# exported by examples/moeprobe.rs and recomputes the entire combination
# math from first principles:
#   1. softmax stability check on probs (sum to 1 over ALL experts)
#   2. order must be the top-k argsort of probs
#   3. weights must be probs renormalized over the SELECTED set (after top-k)
#   4. combined output must equal sum_i w_i * out_i
#   5. no extra scaling factors (scale == 1)
# Exit 0 and PASS only if every case matches within float tolerance.
#
#   python tools/moeverify.py [moeprobe_dir]

import json
import struct
import sys
import math

def rd(path):
    d = open(path, 'rb').read()
    n = len(d) // 4
    return list(struct.unpack('<%df' % n, d[:n * 4]))

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else 'moeprobe'
    cfg = json.loads(open(f'{base}/config.json').read())
    manifest = json.loads(open(f'{base}/manifest.json').read())
    print('config:', cfg)
    if cfg['scale'] != 1.0:
        print('FAIL: expert_weights_scale != 1 -- extra coefficient present')
        return 1
    k = cfg['n_used']
    worst = 0.0
    fails = []
    for case in manifest['cases']:
        tag = case['tag']
        z = rd(f'{base}/{tag}_z.bin')
        probs = rd(f'{base}/{tag}_probs.bin')
        moe = rd(f'{base}/{tag}_moe.bin')
        order = case['order']

        # 1. probs form a distribution over the full expert set
        psum = sum(probs)
        if abs(psum - 1.0) > 1e-4:
            fails.append(f'{tag}: probs sum {psum} != 1')

        # 2. order is the top-k argsort of probs
        expect = sorted(range(len(probs)), key=lambda i: -probs[i])[:k]
        if order != expect:
            fails.append(f'{tag}: order {order} != top{k} {expect}')

        # 3+4. independent combination: renormalize AFTER top-k
        sel_mass = sum(probs[e] for e in order)
        acc = [0.0] * len(z)
        for e in order:
            out = rd(f'{base}/{tag}_out{e}.bin')
            w = probs[e] / sel_mass
            for i in range(len(acc)):
                acc[i] += w * out[i]

        # compare against tapped output, scaled-metric: max abs diff
        # relative to the magnitude of the output vector
        mag = math.sqrt(sum(v * v for v in moe)) / math.sqrt(len(moe))
        maxdiff = max(abs(a - b) for a, b in zip(acc, moe))
        rel = maxdiff / max(mag, 1e-12)
        worst = max(worst, rel)
        status = 'ok' if rel < 1e-4 else 'MISMATCH'
        print(f'{tag}: rel-diff {rel:.2e} (weights {[round(probs[e]/sel_mass,6) for e in order]}) {status}')
        if rel >= 1e-4:
            fails.append(f'{tag}: combination rel-diff {rel}')

    if fails:
        print('FAIL:')
        for f in fails:
            print('  ', f)
        return 1
    print(f'PASS: all cases match, worst rel-diff {worst:.2e}')
    print('verified: softmax over full set, top-k selection, renormalization')
    print('AFTER top-k over exactly the selected mass, no extra coefficients')
    return 0

sys.exit(main())
