// q4_compare — stable A/B harness for qwen4exp decode measurements (Q00 of
// docs/Q4-DECODE-TASKS-RU.md).
//
// Design points:
// - runs engines strictly sequentially, never overlapping inference or builds
// - strips every TENSORHIVE_* env var from the child (TIME must be ABSENT,
//   not set to 0) and always passes --repeat-penalty 1.0 --temp 0
// - records per-run artifacts: argv, stdout, stderr, meta (exit code, parsed
//   metrics, exe fingerprint, telemetry samples before/during/after)
// - this machine is a gaming laptop: 86-90C with SW thermal slowdown active
//   is its NORMAL state. Throttling never invalidates a run by itself;
//   stability is judged by A/A spread plus clock/temp consistency instead.
// - failures (nonzero exit, unparseable output, timeout) are explicit invalid,
//   never silently zero

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Default)]
struct GpuSample {
    temp: f64,
    sm_mhz: f64,
    power_w: f64,
    mem_free_mb: f64,
    throttle_mask: u64,
    ok: bool,
}

impl GpuSample {
    // nvidia-smi clocks_event_reasons bitmask: 0x20 = sw thermal slowdown.
    fn sw_thermal(&self) -> bool {
        self.throttle_mask & 0x20 != 0
    }
}

fn gpu_sample() -> GpuSample {
    let mut s = GpuSample::default();
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu,clocks.current.sm,power.draw,memory.free,clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = out else { return s };
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next().unwrap_or("");
    let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
    if parts.len() < 5 {
        return s;
    }
    s.temp = parts[0].parse().unwrap_or(0.0);
    s.sm_mhz = parts[1].parse().unwrap_or(0.0);
    s.power_w = parts[2].parse().unwrap_or(0.0);
    s.mem_free_mb = parts[3].parse().unwrap_or(0.0);
    let hexm = parts[4].trim_start_matches("0x").trim_start_matches("0X");
    s.throttle_mask = u64::from_str_radix(hexm, 16).unwrap_or(0);
    s.ok = true;
    s
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn exe_fingerprint(path: &str) -> String {
    match std::fs::read(path) {
        Ok(bytes) => format!("fnv1a64:{:016x} size:{}", fnv1a64(&bytes), bytes.len()),
        Err(e) => format!("unreadable:{e}"),
    }
}

struct Args {
    mode: String,
    th_exe: String,
    strata_exe: String,
    strata_workdir: String,
    model: String,
    pack: String,
    native: String,
    expert_profile: String,
    ids: String,
    n: usize,
    out_dir: String,
    rest_s: u64,
    timeout_s: u64,
    tag: String,
}

fn parse_args() -> Args {
    let mut a = Args {
        mode: "aa".into(),
        th_exe: "target/release/tensorhive.exe".into(),
        strata_exe: "D:/strata/q4lite/strata.exe".into(),
        strata_workdir: "D:/strata/work".into(),
        model: "D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf".into(),
        pack: "pack-trunk40".into(),
        native: "trunk40-fix.gguf".into(),
        expert_profile: "pack-trunk40/expert-profile-40x256.bin".into(),
        ids: "760,6511,314,9338,369".into(),
        n: 64,
        out_dir: "q4cmp-out".into(),
        rest_s: 30,
        timeout_s: 900,
        tag: String::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = |it: &mut std::iter::Skip<std::env::Args>| -> String {
            it.next().unwrap_or_else(|| panic!("{k} needs a value"))
        };
        match k.as_str() {
            "--mode" => a.mode = v(&mut it),
            "--th-exe" => a.th_exe = v(&mut it),
            "--strata-exe" => a.strata_exe = v(&mut it),
            "--strata-workdir" => a.strata_workdir = v(&mut it),
            "--model" => a.model = v(&mut it),
            "--pack" => a.pack = v(&mut it),
            "--native" => a.native = v(&mut it),
            "--expert-profile" => a.expert_profile = v(&mut it),
            "--ids" => a.ids = v(&mut it),
            "--n" => a.n = v(&mut it).parse().expect("--n number"),
            "--out-dir" => a.out_dir = v(&mut it),
            "--rest-s" => a.rest_s = v(&mut it).parse().expect("--rest-s number"),
            "--timeout-s" => a.timeout_s = v(&mut it).parse().expect("--timeout-s number"),
            "--tag" => a.tag = v(&mut it),
            other => panic!("unknown arg {other}"),
        }
    }
    a
}

/// Extract the float immediately preceding the first occurrence of `unit`
/// in `line`. Returns None when there is no parseable number.
fn num_before(line: &str, unit: &str) -> Option<f64> {
    let idx = line.find(unit)?;
    let before = line[..idx].trim_end();
    let mut start = before.len();
    for (i, c) in before.char_indices().rev() {
        if c.is_ascii_digit() || c == '.' {
            start = i;
        } else {
            break;
        }
    }
    before[start..].parse().ok()
}

#[derive(Default)]
struct Parsed {
    decode_toks: Option<f64>,
    ms_per_tok: Option<f64>,
    prefill_s: Option<f64>,
    slabs_s: Option<f64>,
    hit_pct: Option<f64>,
    tokens_per_round: Option<f64>,
    ids: Vec<u32>,
    first_ms: Option<f64>,
    first16_mean: Option<f64>,
    first16_p95: Option<f64>,
    rest_mean: Option<f64>,
    rest_p95: Option<f64>,
}

fn parse_output(text: &str) -> Parsed {
    let mut p = Parsed::default();
    for line in text.lines() {
        if let Some(dpos) = line.find("decode") {
            // search AFTER the word decode: tensorhive's summary line also
            // carries the prefill tok/s earlier in the same line
            let rest = &line[dpos..];
            if rest.contains("tok/s") && p.decode_toks.is_none() {
                p.decode_toks = num_before(rest, "tok/s");
                if let Some(mi) = rest.find("ms/tok") {
                    p.ms_per_tok = num_before(&rest[..mi + 6], "ms/tok");
                }
            }
        }
        if line.contains("host slabs") && line.contains(" GB in ") {
            if let Some(pos) = line.find(" GB in ") {
                let rest = &line[pos + 7..];
                p.slabs_s = rest.trim_start().split(|c: char| c == ' ' || c == 's').next().and_then(|w| w.parse().ok());
            }
        }
        if line.contains("expert cache:") && line.contains("% hit") {
            if let Some(pos) = line.find('(') {
                p.hit_pct = line[pos + 1..].split('%').next().and_then(|w| w.parse().ok());
            }
        }
        if line.contains("tokens per round") {
            p.tokens_per_round = num_before(line, "tokens per round");
        }
        // tensorhive bench mode: "[bench] ids: 11751 13 ..."
        if let Some(pos) = line.find("[bench] ids: ") {
            p.ids = line[pos + 13..]
                .split_whitespace()
                .filter_map(|w| w.parse().ok())
                .collect();
        }
        // tensorhive bench steps: uniform key=value tokens
        if line.starts_with("[bench] steps ") {
            for tok in line.split_whitespace() {
                if let Some((k, v)) = tok.split_once('=') {
                    let val: Option<f64> = v.parse().ok();
                    match k {
                        "first_ms" => p.first_ms = val,
                        "f16mean" => p.first16_mean = val,
                        "f16p95" => p.first16_p95 = val,
                        "restmean" => p.rest_mean = val,
                        "restp95" => p.rest_p95 = val,
                        _ => {}
                    }
                }
            }
        }
        // strata generated ids: "output  : 11751 13 561 ..."
        if line.trim_start().starts_with("output") && line.contains(':') && p.ids.is_empty() {
            if let Some(pos) = line.find(':') {
                let cand: Vec<u32> = line[pos + 1..]
                    .split_whitespace()
                    .filter_map(|w| w.parse().ok())
                    .collect();
                if cand.len() >= 4 {
                    p.ids = cand;
                }
            }
        }
        if line.contains("prefill") && line.contains("tok in ") {
            // tensorhive: "prefill 5 tok in 2.2s (2.30 tok/s)"
            if let Some(pos) = line.find("tok in ") {
                let rest = &line[pos + 7..];
                p.prefill_s = rest.trim_start().split('s').next().and_then(|w| w.parse().ok());
            }
        } else if line.contains("prefill") && line.contains("tokens in") && line.contains(" ms") {
            // strata: "prefill 4 tokens in 158.8 ms -> 25.19 tok/s" (kept in ms units, marked by magnitude)
            if let Some(pos) = line.find("tokens in ") {
                let rest = &line[pos + 10..];
                if let Some(ms) = rest.trim_start().split(' ').next().and_then(|w| w.parse::<f64>().ok()) {
                    p.prefill_s = Some(ms / 1000.0);
                }
            }
        }
    }
    p
}

struct RunRec {
    engine: String,
    argv: String,
    exit_ok: bool,
    timed_out: bool,
    wall_s: f64,
    stdout: String,
    stderr: String,
    parsed: Parsed,
    samples: Vec<(f64, GpuSample)>,
    invalid_reason: String,
}

fn build_command(engine: &str, a: &Args) -> (Command, String) {
    if engine == "th" {
        let mut c = Command::new(&a.th_exe);
        c.args([
            "generate",
            "--model", &a.model,
            "--ids", &a.ids,
            "-n", &a.n.to_string(),
            "--temp", "0",
            "--repeat-penalty", "1.0",
        ]);
        // env hygiene: TIME and every other perf toggle must be absent
        for (k, _) in std::env::vars() {
            if k.starts_with("TENSORHIVE_") {
                c.env_remove(&k);
            }
        }
        // Q01 measurement hygiene: bench reporting on, popularity profile
        // read-only — consecutive runs start from byte-identical pinning
        // conditions and the live self-improving profile is never mutated
        c.env("TENSORHIVE_Q4_BENCH", "1");
        c.env("TENSORHIVE_Q4_NOPOPSAVE", "1");
        let live_pop = format!("{}.pop", a.model);
        if std::path::Path::new(&live_pop).exists() {
            c.env("TENSORHIVE_Q4_POPFILE", &live_pop);
        }
        let argv = format!(
            "{} generate --model {} --ids {} -n {} --temp 0 --repeat-penalty 1.0",
            a.th_exe, a.model, a.ids, a.n
        );
        (c, argv)
    } else {
        let mut c = Command::new(&a.strata_exe);
        c.current_dir(&a.strata_workdir);
        c.args([
            "--pack", &a.pack,
            "--native", &a.native,
            "--native-dense-gguf", &a.native,
            "--ple-gguf", &a.model,
            "--expert-profile", &a.expert_profile,
            "--expert-cache", "auto",
            "--prefill", "4096",
            "--max-context", "32768",
            "--kv", "int8",
            "--spec", "2",
            "--vram-reserve-mib", "512",
            "--gpu", "0",
            "--tokens", &a.ids,
            "--max-new", &a.n.to_string(),
        ]);
        let argv = format!(
            "(cd {} && {} --pack {} --native {} --native-dense-gguf {} --ple-gguf {} --expert-profile {} --expert-cache auto --prefill 4096 --max-context 32768 --kv int8 --spec 2 --vram-reserve-mib 512 --gpu 0 --tokens {} --max-new {})",
            a.strata_workdir, a.strata_exe, a.pack, a.native, a.native, a.model, a.expert_profile, a.ids, a.n
        );
        (c, argv)
    }
}

fn run_engine(engine: &str, a: &Args) -> RunRec {
    let (mut cmd, argv) = build_command(engine, a);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let pre = gpu_sample();
    let t0 = Instant::now();
    let mut samples: Vec<(f64, GpuSample)> = vec![(0.0, pre)];
    let spawned = cmd.spawn();
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            return RunRec {
                engine: engine.into(),
                argv,
                exit_ok: false,
                timed_out: false,
                wall_s: 0.0,
                stdout: String::new(),
                stderr: String::new(),
                parsed: Parsed::default(),
                samples,
                invalid_reason: format!("spawn failed: {e}"),
            };
        }
    };
    let mut timed_out = false;
    let timeout = Duration::from_secs(a.timeout_s);
    let mut last_sample = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if t0.elapsed() > timeout {
                    let _ = child.kill();
                    timed_out = true;
                    break;
                }
                if last_sample.elapsed() > Duration::from_secs(3) {
                    samples.push((t0.elapsed().as_secs_f64(), gpu_sample()));
                    last_sample = Instant::now();
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            Err(_) => break,
        }
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let mut stdout = String::new();
    let mut stderr = String::new();
    if let Some(mut so) = child.stdout.take() {
        let mut buf = Vec::new();
        let _ = so.read_to_end(&mut buf);
        stdout = String::from_utf8_lossy(&buf).into_owned();
    }
    if let Some(mut se) = child.stderr.take() {
        let mut buf = Vec::new();
        let _ = se.read_to_end(&mut buf);
        stderr = String::from_utf8_lossy(&buf).into_owned();
    }
    let exit_ok = !timed_out && child.try_wait().map(|s| s.map(|x| x.success()).unwrap_or(false)).unwrap_or(false);
    samples.push((wall_s, gpu_sample()));
    let combined = format!("{stderr}\n{stdout}");
    let parsed = parse_output(&combined);
    let mut invalid_reason = String::new();
    if timed_out {
        invalid_reason = format!("timeout {}s", a.timeout_s);
    } else if !exit_ok {
        invalid_reason = "nonzero exit".into();
    } else if parsed.decode_toks.is_none() {
        invalid_reason = "decode tok/s not found in output".into();
    }
    RunRec {
        engine: engine.into(),
        argv,
        exit_ok,
        timed_out,
        wall_s,
        stdout,
        stderr,
        parsed,
        samples,
        invalid_reason,
    }
}

fn telem_summary(samples: &[(f64, GpuSample)]) -> String {
    let valid: Vec<&GpuSample> = samples.iter().map(|(_, s)| s).filter(|s| s.ok).collect();
    if valid.is_empty() {
        return "no telemetry".into();
    }
    let clocks: Vec<f64> = valid.iter().map(|s| s.sm_mhz).collect();
    let min_c = clocks.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_c = clocks.iter().cloned().fold(0.0f64, f64::max);
    let avg_c = clocks.iter().sum::<f64>() / clocks.len() as f64;
    let max_t = valid.iter().map(|s| s.temp).fold(0.0f64, f64::max);
    let therm_frac = valid.iter().filter(|s| s.sw_thermal()).count() as f64 / valid.len() as f64 * 100.0;
    format!(
        "sm {min_c:.0}-{max_c:.0} avg{avg_c:.0} MHz, maxtemp {max_t:.0}C, swthermal {therm_frac:.0}% of {} samples",
        valid.len()
    )
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|x, y| x.partial_cmp(y).unwrap());
    if s.is_empty() {
        return 0.0;
    }
    s[s.len() / 2]
}

fn main() {
    let a = parse_args();
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let series_dir = if a.tag.is_empty() {
        format!("{}/series-{ts}", a.out_dir)
    } else {
        format!("{}/{}-{ts}", a.out_dir, a.tag)
    };
    std::fs::create_dir_all(&series_dir).expect("create series dir");

    let order: Vec<&str> = match a.mode.as_str() {
        "aa" => vec!["th", "th"],
        "aaaa" => vec!["th", "th", "th", "th"],
        "abba" => vec!["th", "strata", "strata", "th"],
        "baab" => vec!["strata", "th", "th", "strata"],
        "single-a" => vec!["th"],
        "single-b" => vec!["strata"],
        other => panic!("unknown mode {other}"),
    };

    println!("series dir: {series_dir}");
    println!("th fingerprint: {}", exe_fingerprint(&a.th_exe));
    println!("strata fingerprint: {}", exe_fingerprint(&a.strata_exe));

    let mut recs: Vec<RunRec> = Vec::new();
    for (i, eng) in order.iter().enumerate() {
        if i > 0 && a.rest_s > 0 {
            println!("rest {}s between runs", a.rest_s);
            std::thread::sleep(Duration::from_secs(a.rest_s));
        }
        println!("run {}: {} ...", i + 1, eng);
        let rec = run_engine(eng, &a);
        let base = format!("{}/run{}-{}", series_dir, i + 1, eng);
        std::fs::write(format!("{base}.argv.txt"), &rec.argv).ok();
        std::fs::write(format!("{base}.stdout"), &rec.stdout).ok();
        std::fs::write(format!("{base}.stderr"), &rec.stderr).ok();
        let toks = rec.parsed.decode_toks.unwrap_or(0.0);
        let valid = rec.invalid_reason.is_empty();
        println!(
            "run {}: {} decode {:.2} tok/s wall {:.1}s f16 {}ms rest {}ms {} [{}]",
            i + 1,
            eng,
            toks,
            rec.wall_s,
            rec.parsed.first16_mean.map(|v| format!("{v:.1}")).unwrap_or("-".into()),
            rec.parsed.rest_mean.map(|v| format!("{v:.1}")).unwrap_or("-".into()),
            if valid { "valid" } else { "INVALID" },
            telem_summary(&rec.samples),
        );
        if !valid {
            println!("  invalid reason: {}", rec.invalid_reason);
        }
        let meta = format!(
            "engine={}\nargv={}\nexit_ok={}\ntimed_out={}\nwall_s={:.2}\ndecode_toks={}\nms_per_tok={}\nprefill_s={}\nslabs_s={}\nhit_pct={}\ntokens_per_round={}\ninvalid={}\nstdout_fnv={:016x}\ntelemetry={}\nexe_fp={}\n",
            rec.engine,
            rec.argv,
            rec.exit_ok,
            rec.timed_out,
            rec.wall_s,
            rec.parsed.decode_toks.map(|v| format!("{v:.2}")).unwrap_or("none".into()),
            rec.parsed.ms_per_tok.map(|v| format!("{v:.2}")).unwrap_or("none".into()),
            rec.parsed.prefill_s.map(|v| format!("{v:.2}")).unwrap_or("none".into()),
            rec.parsed.slabs_s.map(|v| format!("{v:.2}")).unwrap_or("none".into()),
            rec.parsed.hit_pct.map(|v| format!("{v:.1}")).unwrap_or("none".into()),
            rec.parsed.tokens_per_round.map(|v| format!("{v:.2}")).unwrap_or("none".into()),
            if valid { "no" } else { rec.invalid_reason.as_str() },
            fnv1a64(rec.stdout.as_bytes()),
            telem_summary(&rec.samples),
            exe_fingerprint(if eng == &"th" { &a.th_exe } else { &a.strata_exe }),
        );
        std::fs::write(format!("{base}.meta.txt"), meta).ok();
        recs.push(rec);
    }

    // summary
    let mut sum = String::new();
    sum.push_str(&format!("series {series_dir} mode {} n {} ids {}\n", a.mode, a.n, a.ids));
    for (i, rec) in recs.iter().enumerate() {
        let toks = rec.parsed.decode_toks.unwrap_or(0.0);
        sum.push_str(&format!(
            "run{} {} decode {:.2} tok/s wall {:.1}s slabs {}s prefill {}s hit {}% tpr {} {} [{}]\n",
            i + 1,
            rec.engine,
            toks,
            rec.wall_s,
            rec.parsed.slabs_s.map(|v| format!("{v:.1}")).unwrap_or("?".into()),
            rec.parsed.prefill_s.map(|v| format!("{v:.1}")).unwrap_or("?".into()),
            rec.parsed.hit_pct.map(|v| format!("{v:.1}")).unwrap_or("?".into()),
            rec.parsed.tokens_per_round.map(|v| format!("{v:.2}")).unwrap_or("-".into()),
            if rec.invalid_reason.is_empty() { "valid" } else { "INVALID" },
            telem_summary(&rec.samples),
        ));
    }
    for eng in ["th", "strata"] {
        let vals: Vec<f64> = recs
            .iter()
            .filter(|r| r.engine == eng && r.invalid_reason.is_empty())
            .filter_map(|r| r.parsed.decode_toks)
            .collect();
        if vals.is_empty() {
            continue;
        }
        let med = median(&vals);
        let spread = vals.iter().map(|v| ((v - med).abs() / med) * 100.0).fold(0.0f64, f64::max);
        sum.push_str(&format!(
            "{eng}: valid {} of {}, median {:.2}, max spread {:.1}%, raw {:?}\n",
            vals.len(),
            recs.iter().filter(|r| r.engine == eng).count(),
            med,
            spread,
            vals.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>(),
        ));
        if eng == "th" && vals.len() >= 2 && spread > 5.0 {
            sum.push_str("VERDICT: A/A spread above 5% — machine state unstable, do NOT rank patches on this series; inspect per-run telemetry above and re-run\n");
        } else if eng == "th" && vals.len() >= 2 {
            sum.push_str("VERDICT: A/A spread within 5% — series usable for ranking\n");
        }
    }
    // stdout determinism check across same-engine runs
    for eng in ["th", "strata"] {
        let outs: Vec<u64> = recs
            .iter()
            .filter(|r| r.engine == eng && r.invalid_reason.is_empty())
            .map(|r| fnv1a64(r.stdout.as_bytes()))
            .collect();
        if outs.len() >= 2 {
            let same = outs.iter().all(|&x| x == outs[0]);
            sum.push_str(&format!("{eng}: stdout identical across runs: {same}\n"));
        }
    }
    // cross-engine generated-id comparison: greedy correctness means the
    // sequences should match; report the first divergence index when they do not
    {
        let th_ids = recs.iter().find(|r| r.engine == "th" && !r.parsed.ids.is_empty());
        let st_ids = recs.iter().find(|r| r.engine == "strata" && !r.parsed.ids.is_empty());
        if let (Some(t), Some(s)) = (th_ids, st_ids) {
            let ti = &t.parsed.ids;
            let si = &s.parsed.ids;
            let mut first_div = None;
            for i in 0..ti.len().min(si.len()) {
                if ti[i] != si[i] {
                    first_div = Some(i);
                    break;
                }
            }
            match first_div {
                None if ti.len() == si.len() => sum.push_str(&format!(
                    "ids: identical across engines ({} tokens)\n", ti.len())),
                None => sum.push_str(&format!(
                    "ids: prefix-identical, lengths differ th {} vs strata {}\n", ti.len(), si.len())),
                Some(i) => sum.push_str(&format!(
                    "ids: FIRST DIVERGENCE at index {} (th {} vs strata {}); th len {} strata len {}\n",
                    i, ti[i], si[i], ti.len(), si.len())),
            }
        }
        for (i, rec) in recs.iter().enumerate() {
            if rec.parsed.first16_mean.is_some() || rec.parsed.rest_mean.is_some() {
                sum.push_str(&format!(
                    "run{} {} first_ms {} f16 mean {} p95 {} | rest mean {} p95 {}\n",
                    i + 1,
                    rec.engine,
                    rec.parsed.first_ms.map(|v| format!("{v:.1}")).unwrap_or("-".into()),
                    rec.parsed.first16_mean.map(|v| format!("{v:.2}")).unwrap_or("-".into()),
                    rec.parsed.first16_p95.map(|v| format!("{v:.2}")).unwrap_or("-".into()),
                    rec.parsed.rest_mean.map(|v| format!("{v:.2}")).unwrap_or("-".into()),
                    rec.parsed.rest_p95.map(|v| format!("{v:.2}")).unwrap_or("-".into()),
                ));
            }
        }
    }
    let thm: Vec<f64> = recs.iter().filter(|r| r.engine == "th" && r.invalid_reason.is_empty()).filter_map(|r| r.parsed.decode_toks).collect();
    let stm: Vec<f64> = recs.iter().filter(|r| r.engine == "strata" && r.invalid_reason.is_empty()).filter_map(|r| r.parsed.decode_toks).collect();
    if !thm.is_empty() && !stm.is_empty() {
        sum.push_str(&format!(
            "ratio strata/th medians: {:.2}x ({:.2} vs {:.2})\n",
            median(&stm) / median(&thm),
            median(&stm),
            median(&thm),
        ));
    }
    println!("\n{sum}");
    std::fs::write(format!("{series_dir}/summary.txt"), &sum).ok();
    println!("summary: {series_dir}/summary.txt");
}
