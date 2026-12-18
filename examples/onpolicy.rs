// Experiment (c) of docs/LEARNED-CONTROLLER-RU.md: is the free-running
// "collapse" real degradation or a metric artifact?
//
// Passes (all blanket top-1 substitution for the student, teacher untouched):
//   T-gen     teacher greedy continuation -- floor NLL reference
//   S-gen     student free-running continuation, student logits kept
//   T-over-S  teacher forced over the STUDENT continuation (KV transplant of
//             the shared prompt prefix) -- on-policy KL(T||S) at the student's
//             own positions + teacher NLL of student tokens
//   samples   2 independent temperature-1.0 teacher samples -- calibration:
//             the NLL range of legitimate teacher continuations
//
// The questions:
//   1. does on-policy KL stay at mode-B levels (~0.05-0.1) after the student
//      diverges, or blow up like the cross-context KL (8-11)?
//   2. is the teacher-NLL of the student continuation inside the band of
//      teacher-sample NLLs, or far above?
//
//   onpolicy <model.gguf> [n_positions] [prompt]
// Output: onpolicy.jsonl rows {"type":"pos","pos","kl_onpol","nll_s","nll_t",
//   "nll_s1","nll_s2","agree"} + final {"type":"summary",...}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::{kl_vocab, RefFwd};

fn softmax_log(logits: &[f32]) -> Vec<f64> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut lse = 0f64;
    for &v in logits {
        lse += ((v - mx) as f64).exp();
    }
    let lse = lse.ln() + mx as f64;
    logits.iter().map(|&v| v as f64 - lse).collect()
}

fn nll(logits: &[f32], tok: u32) -> f64 {
    -softmax_log(logits)[tok as usize]
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap()
}

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn sample(logits: &[f32], rng: &mut XorShift) -> u32 {
    let lp = softmax_log(logits);
    let r = rng.uniform();
    let mut acc = 0f64;
    for (i, &l) in lp.iter().enumerate() {
        acc += l.exp();
        if acc >= r {
            return i as u32;
        }
    }
    (lp.len() - 1) as u32
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: onpolicy <model.gguf> [n_positions] [prompt]");
        std::process::exit(2);
    }
    let npos: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(30);
    let prompt = a.get(3).cloned().unwrap_or_else(|| {
        "The history of the steam engine begins in the first century with simple devices. \
         Centuries later, industrial engineers refined the design until it could power \
         factories, ships, and trains across entire continents. One important aspect".to_string()
    });
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    assert!(cfg.is_moe(), "onpolicy needs a MoE model");

    let mut ids = model.tok.encode(&prompt);
    if let Some(bos) = model.bos_token() {
        ids.insert(0, bos);
    }
    let plen = ids.len();
    let ctx = plen + npos + 8;
    let total = plen + npos;
    eprintln!("[onpolicy] prompt {plen} tokens, {npos} decode positions");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("onpolicy.jsonl").unwrap());

    // ---- T-gen: teacher greedy over the full span
    eprintln!("[onpolicy] teacher greedy pass");
    let mut teacher = RefFwd::new(model.clone(), ctx);
    let mut tt: Vec<u32> = Vec::new();
    let mut t_logits: Vec<Vec<f32>> = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = teacher.forward(tok, pos);
        if pos >= plen - 1 {
            t_logits.push(logits.clone());
            tt.push(argmax(&logits));
        }
        tok = argmax(&logits);
    }
    // rows ri correspond to forward positions plen-1+ri; token tt[ri] is what
    // the teacher chose there, and is the INPUT at forward position plen+ri

    // ---- S-gen: student free-running, blanket substitution everywhere
    eprintln!("[onpolicy] student free-running pass");
    let mut stu = RefFwd::new(model.clone(), ctx);
    stu.subst = (0..cfg.n_layer).collect();
    let mut st: Vec<u32> = Vec::new();
    let mut s_logits: Vec<Vec<f32>> = Vec::new();
    let mut tok = ids[0];
    for pos in 0..total {
        if pos < plen {
            tok = ids[pos];
        }
        let (logits, _h) = stu.forward(tok, pos);
        if pos >= plen - 1 {
            s_logits.push(logits.clone());
            st.push(argmax(&logits));
        }
        tok = argmax(&logits);
    }
    let div = (0..npos.min(tt.len()).min(st.len())).find(|&i| tt[i] != st[i]);
    eprintln!("[onpolicy] first token divergence at decode row {:?}", div);

    // ---- T-over-S: teacher forced over the student continuation.
    // The prompt prefix is shared, so transplant the teacher KV for positions
    // < plen and run only the decode span with student tokens as input.
    eprintln!("[onpolicy] teacher-forced pass over student continuation");
    let mut tos = RefFwd::new(model.clone(), ctx);
    tos.kv_copy_prefix_from(&teacher, plen);
    let mut tos_logits: Vec<Vec<f32>> = Vec::new();
    for pos in plen..total {
        let ri = pos - plen; // input token is the student's choice at row ri
        if ri >= st.len() {
            break;
        }
        let (logits, _h) = tos.forward(st[ri], pos);
        tos_logits.push(logits);
    }
    // alignment: tos_logits[j] is the distribution at forward position plen+j,
    // which is the SAME context as s_logits[j+1] (row j+1 = forward plen+j):
    // student row ri is the forward at position plen-1+ri whose input token is
    // st[ri-1]... careful:
    //   student row ri: forward at pos = plen-1+ri, input token = st[ri-1] for ri>=1
    //     (or ids[plen-1] for ri=0), context = student tokens st[0..ri-1]
    //   tos row j: forward at pos = plen+j, input = st[j], context = st[0..j-1]
    //   => same context as student row ri = j+1. So compare s_logits[j+1] with
    //      tos_logits[j]; the student token chosen there is st[j+1].

    // ---- calibration: two independent temperature-1 teacher samples
    let mut samples: Vec<(Vec<u32>, Vec<Vec<f32>>)> = Vec::new();
    for seed in [0x9e3779b97f4a7c15u64, 0x243f6a8885a308d3] {
        eprintln!("[onpolicy] teacher sample pass seed {seed:x}");
        let mut gen = RefFwd::new(model.clone(), ctx);
        gen.kv_copy_prefix_from(&teacher, plen);
        let mut rng = XorShift(seed);
        let mut toks: Vec<u32> = Vec::new();
        let mut lgs: Vec<Vec<f32>> = Vec::new();
        // input at forward plen-1 is ids[plen-1], already processed by teacher;
        // continue from plen with sampled tokens
        // the KV prefix is transplanted, so the first sample draw reuses the
        // teacher distribution at the last prompt position (identical context)
        let l0 = t_logits[0].clone();
        let mut next = sample(&l0, &mut rng);
        for pos in plen..total {
            let (logits, _h) = gen.forward(next, pos);
            lgs.push(logits.clone());
            toks.push(next);
            next = sample(&logits, &mut rng);
        }
        samples.push((toks, lgs));
    }
    // alignment: sample toks[j] is the INPUT at forward plen+j and was drawn
    // from the distribution of the previous forward; sample lgs[j] is the
    // distribution AT forward plen+j (context includes toks[j]).

    // ---- emit per-position rows
    // decode row index ri (0-based over rows): forward position plen-1+ri.
    // use rows ri=1..npos-1 where the on-policy pairing exists.
    for ri in 1..npos {
        if ri + 1 > s_logits.len() || ri > tos_logits.len() {
            break;
        }
        let pos = plen - 1 + ri;
        // on-policy KL: teacher (tos) vs student, same student context.
        // student row ri <-> tos row ri-1
        let kl = kl_vocab(&tos_logits[ri - 1], &s_logits[ri]);
        // teacher NLL of the student token chosen at this row
        let nll_s = nll(&tos_logits[ri - 1], st[ri]);
        // teacher NLL of its own greedy token at this row (floor)
        let nll_t = nll(&t_logits[ri], tt[ri]);
        // teacher-sample NLLs: sample row ri-1 distribution, token = sample's own choice at next step
        let mut nll_s1 = f64::NAN;
        let mut nll_s2 = f64::NAN;
        for (k, (toks, lgs)) in samples.iter().enumerate() {
            if ri - 1 < lgs.len() && ri < toks.len() + 1 && ri - 1 < toks.len() {
                // NLL of the token the sample actually fed at forward plen+ri-1...:
                // toks[ri-1] is the input at forward plen+ri-1, drawn from the
                // distribution at plen+ri-2 = lgs[ri-2]
                if ri >= 2 && ri - 2 < lgs.len() {
                    let v = nll(&lgs[ri - 2], toks[ri - 1]);
                    if k == 0 {
                        nll_s1 = v;
                    } else {
                        nll_s2 = v;
                    }
                }
            }
        }
        let agree = (st[ri] == tt[ri]) as u8;
        let fmt = |v: f64| -> String {
            if v.is_finite() { format!("{v:.4}") } else { "null".to_string() }
        };
        writeln!(
            out,
            "{{\"type\":\"pos\",\"pos\":{pos},\"kl_onpol\":{kl:.5},\"nll_s\":{nll_s:.4},\"nll_t\":{nll_t:.4},\"nll_s1\":{},\"nll_s2\":{},\"agree\":{agree}}}",
            fmt(nll_s1),
            fmt(nll_s2)
        )
        .unwrap();
    }
    out.flush().unwrap();

    // ---- summary
    let rows: Vec<String> = std::fs::read_to_string("onpolicy.jsonl")
        .unwrap()
        .lines()
        .map(|s| s.to_string())
        .collect();
    let mut klsum = 0f64;
    let mut ns = 0f64;
    let mut nt = 0f64;
    let mut n1 = 0f64;
    let mut n2 = 0f64;
    let mut cnt = 0f64;
    let mut c1 = 0f64;
    let mut c2 = 0f64;
    for line in &rows {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        klsum += v["kl_onpol"].as_f64().unwrap();
        ns += v["nll_s"].as_f64().unwrap();
        nt += v["nll_t"].as_f64().unwrap();
        let a = v["nll_s1"].as_f64().unwrap_or(f64::NAN);
        let b = v["nll_s2"].as_f64().unwrap_or(f64::NAN);
        if a.is_finite() {
            n1 += a;
            c1 += 1.0;
        }
        if b.is_finite() {
            n2 += b;
            c2 += 1.0;
        }
        cnt += 1.0;
    }
    eprintln!(
        "[onpolicy] means over {cnt:.0} rows: on-policy KL {:.4} | NLL student {:.3} | NLL teacher-greedy {:.3} | NLL samples {:.3}/{:.3}",
        klsum / cnt,
        ns / cnt,
        nt / cnt,
        n1 / c1.max(1.0),
        n2 / c2.max(1.0)
    );
    writeln!(
        out,
        "{{\"type\":\"summary\",\"rows\":{cnt:.0},\"kl_onpol_mean\":{:.4},\"nll_student_mean\":{:.4},\"nll_teacher_mean\":{:.4},\"nll_sample1_mean\":{:.4},\"nll_sample2_mean\":{:.4},\"first_divergence_row\":{}}}",
        klsum / cnt,
        ns / cnt,
        nt / cnt,
        n1 / c1.max(1.0),
        n2 / c2.max(1.0),
        div.map(|d| d as i64).unwrap_or(-1)
    )
    .unwrap();
    // continuations as text: divergence inspection (repetition vs natural)
    let ttxt = model.tok.decode(&tt);
    let stxt = model.tok.decode(&st);
    for (i, (toks, _)) in samples.iter().enumerate() {
        let x = model.tok.decode(toks);
        writeln!(out, "{{\"type\":\"text\",\"kind\":\"sample{i}\",\"text\":{}}}", serde_json::json!(x)).unwrap();
    }
    writeln!(out, "{{\"type\":\"text\",\"kind\":\"teacher\",\"text\":{}}}", serde_json::json!(ttxt)).unwrap();
    writeln!(out, "{{\"type\":\"text\",\"kind\":\"student\",\"text\":{}}}", serde_json::json!(stxt)).unwrap();
    eprintln!("[onpolicy] done, onpolicy.jsonl");
}
