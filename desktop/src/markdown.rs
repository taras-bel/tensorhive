//! Minimal Markdown-to-runs conversion for assistant messages.
//!
//! Deliberately small: headings, lists, quotes, rules, bold, italic, inline
//! code, fenced code blocks, links. The framework's `rich_text` wants runs; full
//! CommonMark is a later refinement (a pulldown-cmark dependency is not
//! justified until the simple one demonstrably hurts).

/// One block of a message: paragraphs are runs; code blocks are verbatim
/// mono text rendered separately.
#[derive(Debug, Clone)]
pub enum Block {
    Paragraph(Vec<Run>),
    /// `#`..`###` — level 1..3 (deeper levels render as 3).
    Heading { level: u8, runs: Vec<Run> },
    /// One list item; `ordinal` is Some(n) for `1.` lists, `depth` counts
    /// two-space indents so nested lists keep their shape.
    Item { ordinal: Option<u32>, depth: u8, runs: Vec<Run> },
    Quote(Vec<Run>),
    Rule,
    Code { language: String, text: String },
    /// A pipe table: header cells, then rows. Models answer in tables
    /// constantly — raw pipes are unreadable.
    Table { header: Vec<Vec<Run>>, rows: Vec<Vec<Vec<Run>>> },
}

#[derive(Debug, Clone)]
pub enum Run {
    Text(String),
    Bold(String),
    Italic(String),
    Code(String),
    Link { text: String, url: String },
}

thread_local! {
    static PARSED: std::cell::RefCell<std::collections::HashMap<u64, std::rc::Rc<Vec<Block>>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Parse once per distinct text: immediate mode redeclares every visible
/// message each frame, and re-parsing unchanged prose at hundreds of fps is
/// pure waste. Keyed by content hash, so streaming text (which changes)
/// simply gets a fresh entry; the cache is dropped wholesale past a cap
/// rather than tracked — the working set is what is on screen.
pub fn parse_cached(markdown: &str) -> std::rc::Rc<Vec<Block>> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    markdown.hash(&mut h);
    let key = h.finish();
    PARSED.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(hit) = cache.get(&key) {
            return hit.clone();
        }
        if cache.len() > 2048 {
            cache.clear();
        }
        let parsed = std::rc::Rc::new(parse(markdown));
        cache.insert(key, parsed.clone());
        parsed
    })
}

pub fn parse(markdown: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut paragraph_lines: Vec<&str> = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();
    let mut code_lines: Vec<&str> = Vec::new();

    let flush_paragraph = |blocks: &mut Vec<Block>, lines: &mut Vec<&str>| {
        if !lines.is_empty() {
            let joined = lines.join(" ");
            blocks.push(Block::Paragraph(parse_inline(&joined)));
            lines.clear();
        }
    };

    for line in markdown.lines() {
        if let Some(fence) = line.strip_prefix("```") {
            if in_code {
                blocks.push(Block::Code { language: code_lang.clone(), text: code_lines.join("\n") });
                code_lines.clear();
                code_lang.clear();
                in_code = false;
            } else {
                flush_paragraph(&mut blocks, &mut paragraph_lines);
                in_code = true;
                code_lang = fence.trim().to_string();
            }
            continue;
        }
        if in_code {
            code_lines.push(line);
            continue;
        }
        if line.trim().is_empty() {
            flush_paragraph(&mut blocks, &mut paragraph_lines);
            continue;
        }
        // Headings — vault notes are built on them, and a literal `#` in
        // prose is the parser admitting defeat, not a style.
        if line.starts_with('#') {
            let level = line.chars().take_while(|c| *c == '#').count();
            let after = &line[level..];
            if let Some(text) = after.strip_prefix(' ') {
                flush_paragraph(&mut blocks, &mut paragraph_lines);
                blocks.push(Block::Heading { level: level.min(3) as u8, runs: parse_inline(text.trim()) });
                continue;
            }
        }
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        if is_table_row(trimmed) {
            flush_paragraph(&mut blocks, &mut paragraph_lines);
            let cells = split_cells(trimmed);
            if is_separator_row(&cells) {
                continue;
            }
            match blocks.last_mut() {
                Some(Block::Table { rows, .. }) => rows.push(cells.iter().map(|c| parse_inline(c)).collect()),
                _ => blocks.push(Block::Table { header: cells.iter().map(|c| parse_inline(c)).collect(), rows: Vec::new() }),
            }
            continue;
        }
        if trimmed == "---" || trimmed == "***" || trimmed == "___" {
            flush_paragraph(&mut blocks, &mut paragraph_lines);
            blocks.push(Block::Rule);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("> ").or_else(|| (trimmed == ">").then_some("")) {
            flush_paragraph(&mut blocks, &mut paragraph_lines);
            blocks.push(Block::Quote(parse_inline(rest)));
            continue;
        }
        // Lists: each item is its own block — joining items with spaces
        // (the old paragraph behavior) turned every model checklist into
        // one run-on sentence.
        let bullet = ["- ", "* ", "+ ", "• "].iter().find_map(|m| trimmed.strip_prefix(m));
        if let Some(rest) = bullet {
            flush_paragraph(&mut blocks, &mut paragraph_lines);
            blocks.push(Block::Item { ordinal: None, depth: (indent / 2).min(4) as u8, runs: parse_inline(rest) });
            continue;
        }
        if let Some((num, rest)) = ordered_item(trimmed) {
            flush_paragraph(&mut blocks, &mut paragraph_lines);
            blocks.push(Block::Item { ordinal: Some(num), depth: (indent / 2).min(4) as u8, runs: parse_inline(rest) });
            continue;
        }
        paragraph_lines.push(line);
    }
    if in_code {
        blocks.push(Block::Code { language: code_lang, text: code_lines.join("\n") });
    }
    flush_paragraph(&mut blocks, &mut paragraph_lines);
    blocks
}

fn is_table_row(line: &str) -> bool {
    let l = line.trim_end();
    l.starts_with('|') && l.ends_with('|') && l.len() > 2
}

fn split_cells(line: &str) -> Vec<String> {
    let inner = line.trim().trim_start_matches('|').trim_end_matches('|');
    inner.split('|').map(|c| c.trim().to_string()).collect()
}

fn is_separator_row(cells: &[String]) -> bool {
    !cells.is_empty()
        && cells.iter().all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' '))
}

/// `12. text` → (12, "text"). Digits, a dot, a space — nothing looser, or
/// version numbers at a line start ("1.5 is faster") would become lists.
fn ordered_item(line: &str) -> Option<(u32, &str)> {
    let digits = line.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 || digits > 4 {
        return None;
    }
    let rest = line[digits..].strip_prefix(". ")?;
    Some((line[..digits].parse().ok()?, rest))
}

/// Inline parsing: `code`, **bold**, *italic*, [text](url). Single pass,
/// no nesting — adequate for model output in practice.
fn parse_inline(text: &str) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        // Find the earliest special token.
        let positions: Vec<(usize, &str)> = ["`", "**", "*", "["]
            .iter()
            .filter_map(|tok| rest.find(tok).map(|p| (p, *tok)))
            .collect();
        let Some(&(pos, tok)) = positions.iter().min_by_key(|(p, _)| p) else {
            runs.push(Run::Text(rest.to_string()));
            break;
        };
        if pos > 0 {
            runs.push(Run::Text(rest[..pos].to_string()));
        }
        rest = &rest[pos..];
        match tok {
            "`" => {
                if let Some(end) = rest[1..].find('`') {
                    runs.push(Run::Code(rest[1..1 + end].to_string()));
                    rest = &rest[1 + end + 1..];
                } else {
                    runs.push(Run::Text(rest.to_string()));
                    break;
                }
            }
            "**" => {
                if let Some(end) = rest[2..].find("**") {
                    // Bold may wrap code or links ("**Function: `cap_output`**"):
                    // parse the inside, embolden its plain text, keep the rest.
                    for inner in parse_inline(&rest[2..2 + end]) {
                        runs.push(match inner {
                            Run::Text(t) | Run::Italic(t) => Run::Bold(t),
                            other => other,
                        });
                    }
                    rest = &rest[2 + end + 2..];
                } else {
                    runs.push(Run::Text(rest.to_string()));
                    break;
                }
            }
            "*" => {
                if let Some(end) = rest[1..].find('*') {
                    if end > 0 {
                        runs.push(Run::Italic(rest[1..1 + end].to_string()));
                        rest = &rest[1 + end + 1..];
                    } else {
                        runs.push(Run::Text("*".into()));
                        rest = &rest[1..];
                    }
                } else {
                    runs.push(Run::Text(rest.to_string()));
                    break;
                }
            }
            "[" => {
                if let Some(close) = rest.find(']') {
                    let label = &rest[1..close];
                    if rest[close + 1..].starts_with('(') {
                        if let Some(pend) = rest[close + 2..].find(')') {
                            let url = &rest[close + 2..close + 2 + pend];
                            runs.push(Run::Link { text: label.to_string(), url: url.to_string() });
                            rest = &rest[close + 2 + pend + 1..];
                            continue;
                        }
                    }
                    runs.push(Run::Text(rest[..=close].to_string()));
                    rest = &rest[close + 1..];
                } else {
                    runs.push(Run::Text(rest.to_string()));
                    break;
                }
            }
            _ => unreachable!(),
        }
    }
    if runs.is_empty() {
        runs.push(Run::Text(String::new()));
    }
    runs
}


/// Render parsed markdown with the app's prose style. One renderer for the
/// transcript and the vault — one visual language for prose everywhere.
/// Returns a clicked link's URL, if any; the caller decides what opening
/// means (only http(s) is ever handed to the OS).
pub fn render(ui: &mut cpui::Ui<'_>, markdown: &str) -> Option<String> {
    let tk = crate::theme::tokens(ui);
    let t = ui.theme();
    let mut clicked: Option<String> = None;
    let runs_ui = |ui: &mut cpui::Ui<'_>, runs: &[Run], muted: bool| -> Option<String> {
        ui.rich_text::<String>(|r| {
            for run in runs {
                let span = match run {
                    Run::Text(s) => r.text(s),
                    Run::Bold(s) => r.bold(s),
                    Run::Italic(s) => r.italic(s),
                    Run::Code(s) => r.code(s),
                    Run::Link { text, url } => r.link(text, url.clone()),
                };
                if muted {
                    span.muted();
                }
            }
        })
        .line_height(22)
        .selectable()
        .w_fill()
        .clicked_key()
    };
    ui.column().w_fill().gap(8).children(|ui| {
        for block in parse_cached(markdown).iter() {
            let hit = match block {
                Block::Paragraph(runs) => runs_ui(ui, runs, false),
                Block::Heading { level, runs } => {
                    let size = match level {
                        1 => 20.0,
                        2 => 17.0,
                        _ => 15.0,
                    };
                    let text: String = runs.iter().map(run_text).collect();
                    ui.column().w_fill().pt(if *level == 1 { 6 } else { 4 }).children(|ui| {
                        ui.text(text).text_size(size).font_semibold().selectable();
                    });
                    None
                }
                Block::Item { ordinal, depth, runs } => ui
                    .row()
                    .w_fill()
                    .gap(8)
                    .pl(4.0 + *depth as f32 * 18.0)
                    .items_start()
                    .children(|ui| {
                        let marker = match ordinal {
                            Some(n) => format!("{n}."),
                            None => if *depth == 0 { "•".into() } else { "◦".into() },
                        };
                        ui.column().min_w(14).children(|ui| {
                            ui.text(marker).text_color(tk.faint).tabular_nums(true);
                        });
                        runs_ui(ui, runs, false)
                    }),
                Block::Quote(runs) => ui.row().w_fill().gap(10).children(|ui| {
                    ui.column().w(3).h_fill().rounded(2).bg(tk.accent.alpha(0.5)).children(|_| {});
                    runs_ui(ui, runs, true)
                }),
                Block::Rule => {
                    ui.separator();
                    None
                }
                Block::Code { language, text } => {
                    code_block(ui, language, text);
                    None
                }
                Block::Table { header, rows } => table(ui, header, rows),
            };
            if hit.is_some() {
                clicked = hit;
            }
        }
    });
    let _ = t;
    clicked
}

/// A pipe table on a bordered card: header row on the muted plane, rows
/// separated by hairlines, columns sharing the width evenly.
fn table(ui: &mut cpui::Ui<'_>, header: &[Vec<Run>], rows: &[Vec<Vec<Run>>]) -> Option<String> {
    let t = ui.theme();
    let tk = crate::theme::tokens(ui);
    let cols = header.len().max(rows.iter().map(|r| r.len()).max().unwrap_or(0)).max(1) as u32;
    let mut clicked = None;
    ui.column().w_fill().rounded(10).border(1, t.border).children(|ui| {
        ui.grid_cols(cols).w_fill().px(12).py(8).gap_x(12).bg(tk.hover).rounded_t(10).children(|ui| {
            for i in 0..cols as usize {
                let text: String = header.get(i).map(|c| c.iter().map(run_text).collect()).unwrap_or_default();
                ui.text(text).text_sm().font_semibold();
            }
        });
        for row in rows {
            ui.column().w_fill().h(1).bg(t.border).children(|_| {});
            ui.grid_cols(cols).w_fill().px(12).py(8).gap_x(12).children(|ui| {
                for i in 0..cols as usize {
                    let cell: &[Run] = row.get(i).map(|c| c.as_slice()).unwrap_or(&[]);
                    let hit = ui
                        .rich_text::<String>(|r| {
                            for run in cell {
                                match run {
                                    Run::Text(s) => r.text(s),
                                    Run::Bold(s) => r.bold(s),
                                    Run::Italic(s) => r.italic(s),
                                    Run::Code(s) => r.code(s),
                                    Run::Link { text, url } => r.link(text, url.clone()),
                                };
                            }
                        })
                        .text_sm()
                        .selectable()
                        .clicked_key();
                    if hit.is_some() {
                        clicked = hit;
                    }
                }
            });
        }
    });
    clicked
}

fn run_text(run: &Run) -> &str {
    match run {
        Run::Text(s) | Run::Bold(s) | Run::Italic(s) | Run::Code(s) => s,
        Run::Link { text, .. } => text,
    }
}

/// A fenced block: header with the language and a copy action, the body in
/// mono on the code plane. Copy is the one thing everyone does with code in
/// an agent transcript.
pub fn code_block(ui: &mut cpui::Ui<'_>, language: &str, text: &str) {
    let tk = crate::theme::tokens(ui);
    ui.column()
        .w_fill()
        .rounded(10)
        .bg(tk.code)
        .border(1, tk.code_border)
        .children(|ui| {
            ui.row().w_fill().px(12).py(4).items_center().children(|ui| {
                let label = if language.is_empty() { "код" } else { language };
                ui.text(label).text_size(12).text_color(tk.faint);
                ui.spacer();
                if ui
                    .button("Копировать")
                    .icon(cpui::IconName::Copy)
                    .icon_only()
                    .ghost()
                    .small()
                    .tooltip("Копировать")
                    .clicked()
                {
                    ui.copy_text(text);
                }
            });
            ui.column().w_fill().px(14).pb(12).pt(2).children(|ui| {
                ui.text(text).mono().text_size(13).line_height(20).selectable();
            });
        });
}

/// Open an http(s) link in the system browser. Anything else is refused —
/// a model-authored `file:` or `javascript:` URL is not a click away.
pub fn open_url(url: &str) {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return;
    }
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", url]).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_code_blocks_from_paragraphs() {
        let blocks = parse("hello **bold**\n\n```rust\nfn main() {}\n```\n\ntail");
        assert_eq!(blocks.len(), 3);
        assert!(matches!(&blocks[1], Block::Code { language, .. } if language == "rust"));
    }

    #[test]
    fn inline_runs() {
        let runs = parse_inline("use `cargo test` and **carefully** please");
        assert!(runs.iter().any(|r| matches!(r, Run::Code(c) if c == "cargo test")));
        assert!(runs.iter().any(|r| matches!(r, Run::Bold(b) if b == "carefully")));
    }

    #[test]
    fn lists_stay_items_not_run_on_paragraphs() {
        let blocks = parse("Plan:
- read the file
- fix the bug
  - nested
1. first
2. second");
        let items: Vec<_> = blocks.iter().filter(|b| matches!(b, Block::Item { .. })).collect();
        assert_eq!(items.len(), 5, "every line is its own item: {blocks:?}");
        assert!(matches!(blocks[3], Block::Item { depth: 1, ordinal: None, .. }), "nesting kept");
        assert!(matches!(blocks[4], Block::Item { ordinal: Some(1), .. }));
    }

    #[test]
    fn headings_quotes_rules() {
        let blocks = parse("# Title
### Deep
> quoted
---
text");
        assert!(matches!(blocks[0], Block::Heading { level: 1, .. }));
        assert!(matches!(blocks[1], Block::Heading { level: 3, .. }));
        assert!(matches!(blocks[2], Block::Quote(_)));
        assert!(matches!(blocks[3], Block::Rule));
        assert!(matches!(blocks[4], Block::Paragraph(_)));
    }

    #[test]
    fn pipe_tables_become_tables() {
        let blocks = parse("| a | b |\n|---|:-:|\n| 1 | **2** |\n| 3 | 4 |\n\nafter");
        match &blocks[0] {
            Block::Table { header, rows } => {
                assert_eq!(header.len(), 2);
                assert_eq!(rows.len(), 2, "separator row is not data");
            }
            other => panic!("expected table, got {other:?}"),
        }
        assert!(matches!(blocks[1], Block::Paragraph(_)));
    }

    #[test]
    fn version_numbers_are_not_lists() {
        let blocks = parse("1.5 is faster than 1.4");
        assert!(matches!(blocks[0], Block::Paragraph(_)));
    }

    #[test]
    fn bold_wrapping_code_keeps_the_code() {
        let runs = parse_inline("**Function: `cap_output`**, in file");
        assert!(runs.iter().any(|r| matches!(r, Run::Code(c) if c == "cap_output")), "{runs:?}");
        assert!(runs.iter().any(|r| matches!(r, Run::Bold(b) if b == "Function: ")), "{runs:?}");
        assert!(!runs.iter().any(|r| matches!(r, Run::Bold(b) if b.contains('`'))), "no literal backticks: {runs:?}");
    }

    #[test]
    fn unclosed_tokens_degrade_to_text() {
        let runs = parse_inline("a `broken thing");
        assert!(runs.iter().any(|r| matches!(r, Run::Text(_))));
    }
}
