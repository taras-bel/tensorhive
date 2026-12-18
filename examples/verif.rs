// Verifiable quality benchmark (docs/LEARNED-CONTROLLER-RU.md):
// open-ended prose cannot falsify the "substitution preserves quality"
// hypothesis -- divergence there is neutral branching. Tasks with unique
// correct answers are the opposite: they produce high-margin trajectories
// where a flip is a wrong answer, and correctness is programmatically
// checkable. This is the first honest quality measurement of the branch.
//
// Design:
//   - a fixed set of short tasks with machine-checkable answers
//     (arithmetic, series, simple logic, extraction, code completion)
//   - teacher: full top-2 greedy; student: decode-only blanket top-1
//   - the student shares the teacher's prompt computation (decode-only
//     substitution is inactive during the prompt), so the prompt KV prefix
//     is transplanted and only the generation span is recomputed
//   - per task: correctness of both continuations, first divergence row,
//     token agreement
//
//   verif <model.gguf> [gen_tokens=28]
// Output: verif.jsonl rows {"task","teacher_ok","student_ok","div","agree",
//   "ttext","stext"} + {"type":"summary",...}

use std::sync::Arc;
use tensorhive::model::Model;
use tensorhive::reffwd::RefFwd;

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap()
}

struct Task {
    prompt: &'static str,
    // machine-check: the continuation must contain this string (case-insensitive,
    // whitespace-tolerant) -- tasks are phrased so the correct answer is unique
    expect: &'static str,
    kind: &'static str,
}

fn tasks() -> Vec<Task> {
    vec![
        Task { prompt: "What is 347 + 589? Answer with just the number.\nAnswer:", expect: "936", kind: "arith" },
        Task { prompt: "What is 1024 - 687? Answer with just the number.\nAnswer:", expect: "337", kind: "arith" },
        Task { prompt: "Compute 17 times 23. Answer with just the number.\nAnswer:", expect: "391", kind: "arith" },
        Task { prompt: "What is 144 divided by 12? Answer with just the number.\nAnswer:", expect: "12", kind: "arith" },
        Task { prompt: "Continue the sequence with one number: 2, 4, 8, 16,\nAnswer:", expect: "32", kind: "series" },
        Task { prompt: "Continue the sequence with one number: 81, 27, 9, 3,\nAnswer:", expect: "1", kind: "series" },
        Task { prompt: "All cats are animals. Tom is a cat. Therefore Tom is\nAnswer:", expect: "an animal", kind: "logic" },
        Task { prompt: "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes does it take 1 machine to make 1 widget? Answer with just the number.\nAnswer:", expect: "5", kind: "logic" },
        Task { prompt: "Passage: The Amazon river is 6400 kilometers long and flows through Brazil and Peru.\nQuestion: How long is the Amazon river according to the passage? Answer with just the number of kilometers.\nAnswer:", expect: "6400", kind: "extract" },
        Task { prompt: "Passage: Marie Curie won two Nobel prizes, one in 1903 and another in 1911.\nQuestion: In which year did Marie Curie win her second Nobel prize?\nAnswer:", expect: "1911", kind: "extract" },
        Task { prompt: "Complete the Python function:\n\ndef double(x):\n    return", expect: "x * 2", kind: "code" },
        Task { prompt: "Complete the Python function that adds two numbers:\n\ndef add(a, b):\n    return", expect: "a + b", kind: "code" },
        Task { prompt: "Spell the word 'steam' backwards, letter by letter:\nAnswer:", expect: "maets", kind: "manip" },
        Task { prompt: "How many letters are in the word 'engine'? Answer with just the number.\nAnswer:", expect: "6", kind: "manip" },
        Task { prompt: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Answer with just the number.\nAnswer:", expect: "5", kind: "logic" },
    ]
}

fn check(text: &str, expect: &str) -> bool {
    // tolerate whitespace variation; the expectation is a unique short answer
    let norm = |s: &str| s.split_whitespace().collect::<String>().to_lowercase();
    norm(text).contains(&norm(expect))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: verif <model.gguf> [gen_tokens]");
        std::process::exit(2);
    }
    let ngen: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(28);
    let skipfrac: f64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let model = Arc::new(Model::open(&std::path::PathBuf::from(&a[1])).unwrap());
    let cfg = model.cfg.clone();
    assert!(cfg.is_moe(), "verif needs a MoE model");

    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create("verif.jsonl").unwrap());

    let mut n_tok = 0usize;
    let mut ntok_ok_t = 0usize;
    let mut ntok_ok_s = 0usize;
    let mut both_right = 0usize;
    let mut t_only = 0usize;
    let mut s_only = 0usize;
    let mut both_wrong = 0usize;

    for (ti, task) in tasks().iter().enumerate() {
        let mut ids = model.tok.encode(task.prompt);
        if let Some(bos) = model.bos_token() {
            ids.insert(0, bos);
        }
        let plen = ids.len();
        let total = plen + ngen;
        let ctx = total + 8;

        // teacher pass: full top-2 greedy
        let mut teacher = RefFwd::new(model.clone(), ctx);
        let mut tgen: Vec<u32> = Vec::new();
        let mut tok = ids[0];
        for pos in 0..total {
            if pos < plen {
                tok = ids[pos];
            }
            let (logits, _h) = teacher.forward(tok, pos);
            let am = argmax(&logits);
            if pos >= plen - 1 {
                tgen.push(am);
            }
            tok = am;
        }

        // student pass: decode-only top-1; prompt KV shared with teacher
        let mut stu = RefFwd::new(model.clone(), ctx);
        stu.subst = (0..cfg.n_layer).collect();
        if skipfrac > 0.0 {
            let nl = cfg.n_layer;
            let n = (nl as f64 * skipfrac).round() as usize;
            let step = nl as f64 / n.max(1) as f64;
            stu.skip = (0..n).map(|i| (i as f64 * step) as usize).collect();
        }
        stu.abstain = (0..plen).collect();
        stu.kv_copy_prefix_from(&teacher, plen);
        let mut sgen: Vec<u32> = Vec::new();
        // first generated token comes from the teacher-identical position
        // plen-1... no: the student's first row IS position plen-1, but the KV
        // transplant covers positions < plen, so forward at plen-1 cannot be
        // recomputed here (its own KV entry is at plen-1). Instead use the
        // teacher's choice at that row as the first input, matching free-run:
        // the student's first generated token must come from its own forward.
        // Simplest correct scheme: run forwards plen..total with the student's
        // own previous tokens, seeded by the teacher-distribution-free first
        // token -- which is wrong. Correct scheme: recompute position plen-1
        // in the student instance (substitution inactive there anyway, since
        // plen-1 < plen is abstained, but the forward also WRITES the KV entry
        // at plen-1 which the transplant skipped: transplant covered < plen,
        // i.e. positions 0..plen-1 -- wait, kv_copy_prefix_from(t, plen) copies
        // positions 0..plen-1 inclusive? it copies upto=plen entries: positions
        // 0..plen-1. Position plen-1 IS included. So forwards can start at plen.
        let mut tok = tgen[0]; // placeholder, overwritten below
        // seed: the token at position plen is generated AT position plen-1.
        // the student's choice there: recompute? No -- position plen-1 is
        // inside the abstained prompt region, so the student distribution
        // there equals the teacher's; use the teacher's first token as the
        // student's first token (correct-by-construction for decode-only).
        for pos in plen..total {
            let (logits, _h) = stu.forward(tok, pos);
            let am = argmax(&logits);
            sgen.push(am);
            tok = am;
        }
        // alignment note: sgen[0] is the student's SECOND generated token
        // conceptually; prepend the shared first token for comparison
        let mut sgen_full = vec![tgen[0]];
        sgen_full.extend_from_slice(&sgen);
        sgen_full.truncate(tgen.len().max(sgen.len()) + 1);

        let ttext = model.tok.decode(&tgen);
        let stext = model.tok.decode(&sgen_full);
        let tok_t = check(&ttext, task.expect);
        let tok_s = check(&stext, task.expect);
        let div = tgen
            .iter()
            .zip(sgen_full.iter())
            .position(|(x, y)| x != y)
            .map(|d| d as i64)
            .unwrap_or(-1);
        let agree = tgen.iter().zip(sgen_full.iter()).filter(|(x, y)| x == y).count();

        n_tok += 1;
        ntok_ok_t += tok_t as usize;
        ntok_ok_s += tok_s as usize;
        match (tok_t, tok_s) {
            (true, true) => both_right += 1,
            (true, false) => t_only += 1,
            (false, true) => s_only += 1,
            (false, false) => both_wrong += 1,
        }

        eprintln!(
            "[verif] task {ti} ({}): teacher {} student {} div {}",
            task.kind,
            if tok_t { "OK " } else { "x  " },
            if tok_s { "OK " } else { "x  " },
            div
        );
        writeln!(
            out,
            "{{\"task\":{ti},\"kind\":\"{}\",\"teacher_ok\":{},\"student_ok\":{},\"div\":{div},\"agree\":{agree},\"ttext\":{},\"stext\":{}}}",
            task.kind,
            tok_t as u8,
            tok_s as u8,
            serde_json::json!(ttext),
            serde_json::json!(stext)
        )
        .unwrap();
        out.flush().unwrap();
    }

    eprintln!(
        "[verif] accuracy: teacher {ntok_ok_t}/{n_tok} student {ntok_ok_s}/{n_tok} | both-right {both_right} teacher-only {t_only} student-only {s_only} both-wrong {both_wrong}"
    );
    writeln!(
        out,
        "{{\"type\":\"summary\",\"tasks\":{n_tok},\"teacher_acc\":{ntok_ok_t},\"student_acc\":{ntok_ok_s},\"both_right\":{both_right},\"teacher_only\":{t_only},\"student_only\":{s_only},\"both_wrong\":{both_wrong}}}"
    )
    .unwrap();
    eprintln!("[verif] done, verif.jsonl");
}
