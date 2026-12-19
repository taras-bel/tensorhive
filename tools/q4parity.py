"""q4parity — teacher-forced numerical parity harness for qwen4exp.

Compares tensorhive and llama.cpp per-position top-k distributions on
identical fixed token ids. Usage:
  python tools/q4parity.py --llama-url http://127.0.0.1:18088 \
      --model /d/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf \
      --ids 760,6511,314,9338,369,11751,13,561,6511,314

Method: feed the ids to llama-server with logprobs, and run tensorhive in
logits mode over the same ids; compare top-5 ordering per position. Server
logprobs are normalized within position — ordering and gap STRUCTURE are
comparable, absolute values are not.
"""
import argparse, json, subprocess, sys, urllib.request

def llama_logprobs(url, ids):
    """Per-position teacher-forced distributions: one completion request per
    prefix; the generated token's top_logprobs = prediction at that position.
    Prompt caching makes the sweep cheap."""
    out = []
    for plen in range(1, len(ids) + 1):
        req = urllib.request.Request(
            url.rstrip("/") + "/completion",
            data=json.dumps({
                "prompt": ids[:plen],
                "n_predict": 1, "temperature": 0.0, "n_probs": 6,
                "cache_prompt": True,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read())
        cp = resp.get("completion_probabilities") or resp.get("completion_logprobs") or []
        if not cp:
            raise RuntimeError("no per-token probabilities in response")
        out.append([(t["id"], round(t["logprob"], 3)) for t in cp[0]["top_logprobs"][:5]])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-url", default="http://127.0.0.1:18088")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--th", default="./target/release/tensorhive.exe")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",")]

    print(f"[*] llama-server completion over {len(ids)} ids ...", flush=True)
    llama_top = llama_logprobs(args.llama_url, ids)
    if not llama_top:
        print("[!] no completion_logprobs in response — server flags?", file=sys.stderr)
        print(json.dumps(resp)[:500], file=sys.stderr)
        sys.exit(2)

    print(f"[*] tensorhive logits over the same ids ...", flush=True)
    out = subprocess.run(
        [args.th, "logits", "--model", args.model, "--ids", args.ids],
        capture_output=True, text=True, timeout=3600,
    )
    th_top = []
    doc = json.loads(out.stdout)
    for pos in doc["positions"]:
        th_top.append([(int(t[0]), round(float(t[1]), 3)) for t in pos["top"][:5]])
    if not th_top:
        print("[!] no tensorhive logits parsed; stderr tail:", file=sys.stderr)
        print(out.stderr[-800:], file=sys.stderr)
        sys.exit(2)

    n = min(len(llama_top), len(th_top))
    agree = 0
    exact5 = 0
    for i in range(n):
        lt = [t for t, _ in llama_top[i]]
        tt = [t for t, _ in th_top[i]]
        if lt and tt and lt[0] == tt[0]:
            agree += 1
        if lt == tt:
            exact5 += 1
        mark = "OK " if lt and tt and lt[0] == tt[0] else "DIFF"
        print(f"pos{i}: [{mark}] llama {llama_top[i][:3]}  th {th_top[i][:3]}")
    print(f"top-1 agreement: {agree}/{n}; exact top-5 ordering: {exact5}/{n}")

if __name__ == "__main__":
    main()
