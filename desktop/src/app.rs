//! The TensorHive desktop shell: sidebar (conversations, models, downloads,
//! catalog), engine status bar, document-style transcript, composer.
//! All async work lives on threads and reports through one channel; the UI
//! applies intents after declaration closures, cpui-style.

use crate::{chat, engine, models, theme, widgets};
use cpui::{App, IconName, Ui, Waker};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

/// One event type for every background thread — engine lifecycle, HF
/// queries, downloads, token streaming. Wakers wake the same redraw.
enum Event {
    Engine(engine::EngineStatus),
    Models(Vec<models::LocalModel>),
    Catalog(Vec<models::CatalogModel>),
    Download(models::DownloadProgress),
    /// A completion token fragment for the generation in flight.
    Token(String),
    /// Generation finished — `Err(msg)` on transport failure.
    GenDone(Result<(), String>),
}

#[derive(Clone, Serialize, Deserialize)]
struct Convo {
    id: String,
    title: String,
    messages: Vec<chat::Msg>,
}

pub struct HiveApp {
    tx: Option<Sender<Event>>,
    rx: Option<Receiver<Event>>,
    waker: Option<Waker>,
    engine_state: Arc<engine::EngineState>,
    engine_bin: Option<PathBuf>,
    engine: engine::EngineStatus,

    convos: Vec<Convo>,
    active: usize,
    input: String,
    generating: bool,
    /// The convo id the in-flight generation belongs to — tokens must land
    /// there even if the user switched chats meanwhile.
    gen_convo: String,
    /// A cloned socket whose shutdown aborts the in-flight stream.
    abort_sock: Arc<Mutex<Option<std::net::TcpStream>>>,

    local_models: Vec<models::LocalModel>,
    catalog: Vec<models::CatalogModel>,
    catalog_open: bool,
    downloads: BTreeMap<String, models::DownloadProgress>,
    quant_choice: std::collections::HashMap<String, String>,

    scroll_needed: bool,
    load_error: Option<String>,
    /// Tests build fixture convos that must never reach the user's disk.
    persist: bool,
}

impl HiveApp {
    pub fn new() -> Self {
        HiveApp {
            tx: None,
            rx: None,
            waker: None,
            engine_state: engine::EngineState::new(Arc::new(|_| {})),
            engine_bin: engine::engine_bin(),
            engine: engine::EngineStatus::default(),
            convos: load_convos().unwrap_or_else(|| vec![Convo {
                id: "c1".into(),
                title: "New chat".into(),
                messages: vec![],
            }]),
            active: 0,
            input: String::new(),
            generating: false,
            gen_convo: String::new(),
            abort_sock: Arc::new(Mutex::new(None)),
            local_models: vec![],
            catalog: vec![],
            catalog_open: false,
            downloads: BTreeMap::new(),
            quant_choice: Default::default(),
            scroll_needed: false,
            load_error: None,
            persist: true,
        }
    }

    /// First-frame wiring: the channel and the engine's emit callback both
    /// need the waker, which only exists once the app is running.
    fn ensure_wiring(&mut self, ui: &mut Ui<'_>) {
        if self.tx.is_some() {
            return;
        }
        let (tx, rx) = channel::<Event>();
        self.tx = Some(tx.clone());
        self.rx = Some(rx);
        let waker = ui.waker();
        self.waker = Some(waker.clone());
        let tx_engine = tx.clone();
        let wake = waker.clone();
        self.engine_state = engine::EngineState::new(Arc::new(move |s| {
            let _ = tx_engine.send(Event::Engine(s.clone()));
            wake.wake();
        }));
        self.engine = self.engine_state.current();
        self.refresh_models();
        self.refresh_catalog();
    }

    fn spawn<F: FnOnce(Sender<Event>) + Send + 'static>(&self, f: F) {
        let Some(tx) = self.tx.clone() else { return };
        let w = self.waker.clone();
        std::thread::spawn(move || {
            f(tx);
            if let Some(w) = w {
                w.wake();
            }
        });
    }

    fn refresh_models(&self) {
        self.spawn(|tx| {
            let _ = tx.send(Event::Models(models::scan_local()));
        });
    }

    fn refresh_catalog(&self) {
        self.spawn(|tx| {
            let ram = probe_ram_gb().unwrap_or(16.0);
            let _ = tx.send(Event::Catalog(models::catalog(ram)));
        });
    }

    fn drain_events(&mut self) {
        let Some(rx) = &self.rx else { return };
        while let Ok(ev) = rx.try_recv() {
            match ev {
                Event::Engine(s) => self.engine = s,
                Event::Models(m) => self.local_models = m,
                Event::Catalog(c) => self.catalog = c,
                Event::Download(d) => {
                    if d.status == "done" {
                        self.refresh_models();
                    }
                    self.downloads.insert(d.id.clone(), d);
                }
                Event::Token(t) => {
                    if let Some(c) = self.convos.iter_mut().find(|c| c.id == self.gen_convo) {
                        if let Some(last) = c.messages.last_mut() {
                            if last.role == "assistant" {
                                last.content.push_str(&t);
                            }
                        }
                    }
                    self.scroll_needed = true;
                }
                Event::GenDone(res) => {
                    self.generating = false;
                    if let Err(e) = res {
                        if let Some(c) = self.convos.iter_mut().find(|c| c.id == self.gen_convo) {
                            if let Some(last) = c.messages.last_mut() {
                                if last.role == "assistant" {
                                    last.content.push_str(&format!("\n[error: {e}]"));
                                }
                            }
                        }
                    }
                    if self.persist {
                        save_convos(&self.convos);
                    }
                }
            }
        }
    }

    fn load_model(&mut self, m: &models::LocalModel) {
        if self.engine.state == "loading" || m.incomplete.is_some() {
            return;
        }
        let Some(bin) = self.engine_bin.clone() else {
            self.load_error =
                Some("tensorhive.exe не найден — задайте TENSORHIVE_BIN".into());
            return;
        };
        self.load_error = None;
        let arch = format!("{}|{}", m.template, m.arch);
        let _ = engine::load(self.engine_state.clone(), bin, m.path.clone(), arch);
    }

    fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.generating || self.engine.state != "ready" {
            return;
        }
        self.input.clear();
        let convo = &mut self.convos[self.active];
        if convo.messages.is_empty() {
            convo.title = text.chars().take(40).collect();
        }
        convo.messages.push(chat::Msg::user(text));
        convo.messages.push(chat::Msg::assistant(""));
        self.gen_convo = convo.id.clone();

        let tmpl = self
            .engine
            .arch
            .as_deref()
            .and_then(|a| a.split('|').next())
            .unwrap_or("plain")
            .to_string();
        let port = self.engine.port;
        self.generating = true;
        self.scroll_needed = true;

        // Render without the empty assistant placeholder.
        let (prompt, stop) =
            chat::render_chat(&tmpl, &convo.messages[..convo.messages.len() - 1]);
        let abort = self.abort_sock.clone();
        self.spawn(move |tx| {
            let res = chat::stream_completion(port, &prompt, &stop, &abort, &mut |t| {
                let _ = tx.send(Event::Token(t.to_string()));
            });
            let _ = tx.send(Event::GenDone(res));
        });
    }

    fn stop_gen(&mut self) {
        if let Ok(mut g) = self.abort_sock.lock() {
            if let Some(s) = g.take() {
                use std::net::Shutdown;
                let _ = s.shutdown(Shutdown::Both);
            }
        }
        self.generating = false;
    }

    fn new_chat(&mut self) {
        let id = format!(
            "c{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        );
        self.convos.insert(
            0,
            Convo { id, title: "New chat".into(), messages: vec![] },
        );
        self.active = 0;
    }
}

// ── persistence ──────────────────────────────────────────────────────────

fn data_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let d = base.join("tensorhive");
    let _ = std::fs::create_dir_all(&d);
    d
}

fn convos_path() -> PathBuf {
    data_dir().join("convos.json")
}

fn load_convos() -> Option<Vec<Convo>> {
    let text = std::fs::read_to_string(convos_path()).ok()?;
    let v: Vec<Convo> = serde_json::from_str(&text).ok()?;
    (!v.is_empty()).then_some(v)
}

fn save_convos(convos: &[Convo]) {
    if let Ok(text) = serde_json::to_string(convos) {
        let _ = std::fs::write(convos_path(), text);
    }
}

fn probe_ram_gb() -> Option<f64> {
    if let Ok(v) = std::env::var("TENSORHIVE_RAM_GB") {
        return v.parse().ok();
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStat {
            len: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virt: u64,
            avail_virt: u64,
            avail_ext: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(buf: *mut MemStat) -> i32;
        }
        unsafe {
            let mut st: MemStat = std::mem::zeroed();
            st.len = std::mem::size_of::<MemStat>() as u32;
            if GlobalMemoryStatusEx(&mut st) != 0 {
                return Some(st.total_phys as f64 / 1e9);
            }
        }
    }
    #[cfg(unix)]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                if line.starts_with("MemTotal:") {
                    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
                    return Some(kb / 1e6);
                }
            }
        }
    }
    None
}

// ── intents ──────────────────────────────────────────────────────────────

#[derive(Default)]
struct Intents {
    new_chat: bool,
    select_convo: Option<usize>,
    load_model: Option<usize>,
    unload: bool,
    toggle_catalog: bool,
    download: Option<String>, // repo
    quant_pick: Option<(String, String)>, // repo → file
    send: bool,
    stop: bool,
}

// ── view ─────────────────────────────────────────────────────────────────

impl App for HiveApp {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        self.ensure_wiring(ui);
        self.drain_events();

        let mut it = Intents::default();
        let rail = ui.window_size().0 < theme::AUTO_RAIL_MAX;

        ui.row().fill().children(|ui| {
            render_sidebar(ui, self, rail, &mut it);
            // 1px separator — the house style draws borders as lines.
            let t = ui.theme();
            ui.column().w(1).h_fill().bg(t.border).children(|_| {});
            render_main(ui, self, &mut it);
        });

        // Apply intents after closures — immediate-mode borrow discipline.
        if it.new_chat {
            self.new_chat();
        }
        if let Some(i) = it.select_convo {
            self.active = i.min(self.convos.len().saturating_sub(1));
            self.scroll_needed = true;
        }
        if let Some(i) = it.load_model {
            if let Some(m) = self.local_models.get(i).cloned() {
                self.load_model(&m);
            }
        }
        if it.unload {
            self.engine_state.stop();
        }
        if it.toggle_catalog {
            self.catalog_open = !self.catalog_open;
        }
        if let Some((repo, file)) = it.quant_pick {
            self.quant_choice.insert(repo, file);
        }
        if let Some(repo) = it.download {
            let file = self.quant_choice.get(&repo).cloned().unwrap_or_default();
            if !file.is_empty() {
                let dir = models::download_dir();
                self.spawn(move |tx| {
                    let _ = models::download_set(&repo, &file, &dir, |p| {
                        let _ = tx.send(Event::Download(p));
                    });
                });
            }
        }
        if it.send {
            self.send();
        }
        if it.stop {
            self.stop_gen();
        }
    }
}

fn render_sidebar(ui: &mut Ui<'_>, app: &HiveApp, rail: bool, it: &mut Intents) {
    let t = ui.theme();
    let tk = theme::tokens(ui);
    let w = if rail { theme::SIDEBAR_RAIL_W } else { theme::SIDEBAR_W };
    ui.column()
        .h_fill()
        .w(w)
        .bg(tk.sidebar)
        .children(|ui| {
            // Brand
            ui.row()
                .w_fill()
                .px(if rail { 8 } else { 12 })
                .pt(12)
                .pb(6)
                .gap(8)
                .items_center()
                .children(|ui| {
                    widgets::logo(ui, 20.0);
                    if !rail {
                        ui.text("TensorHive").font_semibold().text_sm();
                        ui.spacer();
                        if widgets::icon_button(ui, IconName::Plus, "Новый чат") {
                            it.new_chat = true;
                        }
                    }
                });
            if rail {
                ui.row().w_fill().justify_center().children(|ui| {
                    if ui.button("+").ghost().tooltip("Новый чат").clicked() {
                        it.new_chat = true;
                    }
                });
                return;
            }

            ui.scroll().w_fill().h_fill().children(|ui| {
                ui.column().w_fill().px(8).pb(12).children(|ui| {
                    // ── Conversations ──
                    widgets::section_label(ui, "Чаты");
                    for (i, c) in app.convos.iter().enumerate() {
                        let sel = i == app.active;
                        let label = if c.title.is_empty() { "New chat" } else { c.title.as_str() };
                        let (_, resp) = ui
                            .row()
                            .w_fill()
                            .px(10)
                            .py(6)
                            .gap(8)
                            .rounded(7)
                            .bg(if sel { tk.selected } else { cpui::Color::hex(0x000000).alpha(0.0) })
                            .hover(|s| if sel { s } else { s.bg(tk.hover) })
                            .children_with_response(|ui| {
                                ui.icon(IconName::MessageSquare).size(13).text_color(tk.faint);
                                ui.text(label).text_size(13).truncate();
                            });
                        if resp.hovered() {
                            ui.set_cursor(cpui::CursorIcon::Pointer);
                        }
                        if resp.clicked() {
                            it.select_convo = Some(i);
                        }
                    }

                    // ── Models ──
                    widgets::section_label(ui, "Модели");
                    if app.local_models.is_empty() {
                        ui.row().px(10).children(|ui| {
                            ui.text("локальных .gguf пока нет — скачайте из каталога ниже")
                                .text_size(11)
                                .text_color(tk.faint);
                        });
                    }
                    for (i, m) in app.local_models.iter().enumerate() {
                        let loaded = app.engine.model.as_deref() == Some(m.path.as_str());
                        let (_, resp) = ui
                            .column()
                            .w_fill()
                            .px(10)
                            .py(7)
                            .gap(2)
                            .rounded(8)
                            .border(1, if loaded { tk.accent } else { t.border })
                            .bg(if loaded { tk.accent_soft } else { cpui::Color::hex(0x000000).alpha(0.0) })
                            .hover(|s| s.border(1, t.border_strong))
                            .children_with_response(|ui| {
                                ui.row().w_fill().gap(6).items_center().children(|ui| {
                                    ui.text(&m.name).text_size(13).truncate();
                                    if loaded {
                                        widgets::chip(ui, "загружена", Some(tk.success));
                                    }
                                });
                                ui.row().w_fill().gap(6).items_center().children(|ui| {
                                    ui.text(format!(
                                        "{:.1} GB · {}",
                                        m.size_bytes as f64 / 1e9,
                                        m.arch
                                    ))
                                    .text_size(11)
                                    .text_color(tk.faint);
                                    if let Some(inc) = &m.incomplete {
                                        ui.text(format!("· неполная ({inc})"))
                                            .text_size(11)
                                            .text_color(tk.danger)
                                            .truncate();
                                    }
                                });
                            });
                        if resp.hovered() {
                            ui.set_cursor(cpui::CursorIcon::Pointer);
                        }
                        if resp.clicked() {
                            it.load_model = Some(i);
                        }
                    }

                    // ── Downloads ──
                    if !app.downloads.is_empty() {
                        widgets::section_label(ui, "Загрузки");
                        for d in app.downloads.values() {
                            ui.column()
                                .w_fill()
                                .px(10)
                                .py(7)
                                .gap(4)
                                .rounded(8)
                                .border(1, t.border)
                                .bg(t.surface)
                                .children(|ui| {
                                    ui.text(&d.file).text_size(12).truncate();
                                    widgets::progress_bar(
                                        ui,
                                        if d.total > 0 {
                                            d.downloaded as f32 / d.total as f32
                                        } else {
                                            0.0
                                        },
                                    );
                                    ui.text(format!(
                                        "{}{} — {:.1} GB / {}",
                                        d.status,
                                        d.error
                                            .as_deref()
                                            .map(|e| format!(": {e}"))
                                            .unwrap_or_default(),
                                        d.downloaded as f64 / 1e9,
                                        if d.total > 0 {
                                            format!("{:.1} GB", d.total as f64 / 1e9)
                                        } else {
                                            "?".into()
                                        },
                                    ))
                                    .text_size(11)
                                    .text_color(tk.faint);
                                });
                        }
                    }

                    // ── Catalog ──
                    ui.row().w_fill().px(10).pt(14).pb(4).items_center().children(|ui| {
                        let arrow = if app.catalog_open { "▲" } else { "▼" };
                        if ui
                            .button(format!("Каталог HuggingFace {arrow}"))
                            .ghost()
                            .small()
                            .clicked()
                        {
                            it.toggle_catalog = true;
                        }
                    });
                    if app.catalog_open {
                        if app.catalog.is_empty() {
                            ui.row().px(10).children(|ui| {
                                ui.text("загружаю каталог…")
                                    .text_size(11)
                                    .text_color(tk.faint);
                            });
                        }
                        for c in &app.catalog {
                            let fit_color = if c.fit.starts_with("comfortable") {
                                tk.success
                            } else if c.fit.starts_with("tight") {
                                tk.warning
                            } else {
                                tk.danger
                            };
                            ui.column()
                                .w_fill()
                                .px(10)
                                .py(7)
                                .gap(4)
                                .rounded(8)
                                .border(1, t.border)
                                .bg(t.surface)
                                .children(|ui| {
                                    ui.row().w_fill().items_center().gap(6).children(|ui| {
                                        ui.text(&c.name).text_size(13).font_medium().truncate();
                                        ui.spacer();
                                        widgets::chip(ui, &c.fit, Some(fit_color));
                                    });
                                    ui.text(format!("{} · ~{:.1} GB", c.arch, c.est_q4_gb))
                                        .text_size(11)
                                        .text_color(tk.faint);
                                    ui.text(&c.note)
                                        .text_size(11)
                                        .text_color(tk.faint)
                                        .line_height(15);
                                    if !c.files.is_empty() {
                                        ui.row().w_fill().gap(6).items_center().children(|ui| {
                                            let mut sel = app
                                                .quant_choice
                                                .get(&c.repo)
                                                .cloned()
                                                .unwrap_or_else(|| c.files[0].clone());
                                            let items: Vec<(String, String)> = c
                                                .files
                                                .iter()
                                                .map(|f| (f.clone(), f.clone()))
                                                .collect();
                                            let changed =
                                                ui.select(&mut sel, &items).small().w_fill().changed();
                                            if changed {
                                                it.quant_pick = Some((c.repo.clone(), sel));
                                            }
                                            if ui.button("скачать").small().primary().clicked() {
                                                it.download = Some(c.repo.clone());
                                            }
                                        });
                                    }
                                });
                        }
                    }
                });
            });
        });
}

fn render_main(ui: &mut Ui<'_>, app: &mut HiveApp, it: &mut Intents) {
    let t = ui.theme();
    let tk = theme::tokens(ui);
    ui.column().h_fill().w_fill().children(|ui| {
        // ── Top bar ──
        ui.row()
            .w_fill()
            .h(46)
            .px(16)
            .gap(8)
            .items_center()
            .children(|ui| {
                widgets::status_dot(ui, &app.engine.state);
                let label: String = match app.engine.state.as_str() {
                    "ready" => app
                        .engine
                        .model
                        .as_deref()
                        .map(short_name)
                        .unwrap_or("model")
                        .to_string(),
                    "loading" => "загрузка…".into(),
                    "error" => "engine error".into(),
                    _ => "no model".into(),
                };
                ui.text(label).text_size(13).font_semibold().truncate();
                if app.engine.state == "ready" {
                    widgets::chip(ui, &format!("127.0.0.1:{}", app.engine.port), None);
                }
                if !app.engine.detail.is_empty() {
                    ui.text(format!("— {}", app.engine.detail))
                        .text_size(11)
                        .text_color(tk.faint)
                        .truncate();
                }
                if let Some(e) = &app.load_error {
                    ui.text(e).text_size(11).text_color(tk.danger).truncate();
                }
                ui.spacer();
                if app.engine.state == "ready" || app.engine.state == "loading" {
                    if ui.button("выгрузить").small().outline().clicked() {
                        it.unload = true;
                    }
                }
            });
        ui.row().w_fill().h(1).bg(t.border).children(|_| {});

        // ── Transcript ──
        let convo_empty = app
            .convos
            .get(app.active)
            .map(|c| c.messages.is_empty())
            .unwrap_or(true);
        let gen_convo_active = app
            .convos
            .get(app.active)
            .map(|c| c.id == app.gen_convo)
            .unwrap_or(false);
        ui.scroll().w_fill().h_fill().stick_to_end().children(|ui| {
            if convo_empty {
                ui.column()
                    .w_fill()
                    .h_fill()
                    .items_center()
                    .justify_center()
                    .gap(10)
                    .children(|ui| {
                        widgets::logo(ui, 44.0);
                        ui.text("TensorHive").text_size(22).font_bold();
                        ui.text(if app.engine.state == "ready" {
                            "модель загружена — спрашивайте"
                        } else {
                            "выберите модель слева, чтобы загрузить её, или скачайте из каталога HuggingFace"
                        })
                        .text_size(13)
                        .text_color(tk.faint);
                    });
            } else {
                ui.row().w_fill().justify_center().children(|ui| {
                    ui.column()
                        .w_fill()
                        .max_w(theme::CONTENT_MAX_W)
                        .px(24)
                        .py(20)
                        .gap(14)
                        .children(|ui| {
                            if let Some(c) = app.convos.get(app.active) {
                                for m in &c.messages {
                                    ui.column().w_fill().gap(3).children(|ui| {
                                        ui.text(if m.role == "user" { "ВЫ" } else { "TENSORHIVE" })
                                            .text_size(11)
                                            .font_semibold()
                                            .letter_spacing(0.5)
                                            .text_color(if m.role == "user" {
                                                tk.accent
                                            } else {
                                                tk.faint
                                            });
                                        if m.role == "user" {
                                            ui.row()
                                                .px(12)
                                                .py(8)
                                                .rounded(8)
                                                .bg(tk.bubble)
                                                .children(|ui| {
                                                    ui.text(&m.content)
                                                        .text_size(14)
                                                        .line_height(22);
                                                });
                                        } else {
                                            ui.text(if m.content.is_empty()
                                                && app.generating
                                                && gen_convo_active
                                            {
                                                "…"
                                            } else {
                                                m.content.as_str()
                                            })
                                            .text_size(14)
                                            .line_height(22);
                                        }
                                    });
                                }
                            }
                        });
                });
            }
        });

        // ── Composer ──
        ui.row().w_fill().h(1).bg(t.border).children(|_| {});
        ui.row().w_fill().px(24).py(12).justify_center().children(|ui| {
            ui.row().w_fill().max_w(theme::CONTENT_MAX_W).gap(8).items_end().children(|ui| {
                let ready = app.engine.state == "ready";
                let submitted = ui
                    .textarea(&mut app.input)
                    .placeholder(if ready {
                        "сообщение…  (Enter — отправить)"
                    } else {
                        "сначала загрузите модель"
                    })
                    .multiline(2)
                    .max_rows(8)
                    .w_fill()
                    .disabled(!ready)
                    .submitted();
                if submitted {
                    it.send = true;
                }
                if app.generating {
                    if ui.button("стоп").danger().clicked() {
                        it.stop = true;
                    }
                } else if ui
                    .button("отправить")
                    .primary()
                    .disabled(!ready || app.input.trim().is_empty())
                    .clicked()
                {
                    it.send = true;
                }
            });
        });
    });
}

fn short_name(p: &str) -> &str {
    p.rsplit(['\\', '/']).next().unwrap_or(p)
}

impl Drop for HiveApp {
    fn drop(&mut self) {
        self.engine_state.kill_child();
        if self.persist {
            save_convos(&self.convos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cpui_test::{Harness, Setup};

    /// A fixture app with the wiring pre-stubbed: `ensure_wiring` returns
    /// early when tx is already set, so no threads spawn and no engine
    /// state is overwritten — snapshots pin exactly what we hand them.
    fn fixture_app() -> HiveApp {
        let (tx, rx) = channel::<Event>();
        let mut app = HiveApp::new();
        app.tx = Some(tx);
        app.rx = Some(rx);
        app.persist = false;
        // A real convos.json from a previous run must not leak into pins.
        app.convos = vec![Convo { id: "c1".into(), title: "New chat".into(), messages: vec![] }];
        app.active = 0;
        app
    }

    fn model(path: &str, name: &str, gb: u64, arch: &str, template: &str) -> models::LocalModel {
        models::LocalModel {
            path: path.into(),
            name: name.into(),
            size_bytes: gb * 1_000_000_000,
            arch: arch.into(),
            template: template.into(),
            incomplete: None,
        }
    }

    #[test]
    fn shell_idle_snapshot() {
        let mut app = fixture_app();
        app.local_models = vec![
            model("D:\\models\\qwen3-8b-q4_k_m.gguf", "qwen3-8b-q4_k_m.gguf", 4, "qwen3", "chatml"),
            model("D:\\models\\gemma-3-4b-it-q4_k_m.gguf", "gemma-3-4b-it-q4_k_m.gguf", 2, "gemma3", "gemma"),
        ];
        let mut h = Harness::with(
            Setup::new().size(1180, 800).theme(crate::theme::dark()),
            app,
        );
        h.assert_snapshot("shell_idle");
    }

    #[test]
    fn shell_ready_chat_snapshot() {
        let mut app = fixture_app();
        app.engine = engine::EngineStatus {
            state: "ready".into(),
            model: Some("D:\\models\\qwen3-8b-q4_k_m.gguf".into()),
            arch: Some("chatml|qwen3".into()),
            port: 8489,
            detail: String::new(),
        };
        app.local_models = vec![
            model("D:\\models\\qwen3-8b-q4_k_m.gguf", "qwen3-8b-q4_k_m.gguf", 4, "qwen3", "chatml"),
            model("D:\\models\\mixtral-8x22b-q2_k.gguf", "dolphin-mixtral-q2_k.gguf", 52, "mixtral", "mistral"),
        ];
        app.convos[0].title = "оптимизация prefill".into();
        app.convos[0].messages = vec![
            chat::Msg::user("why is decode disk-bound on 8x22b?"),
            chat::Msg::assistant(
                "Routing is nearly uniform, so statistical prefetch doesn't pay: every token pulls ~12GB of experts from NVMe at ~13GB/s — the ceiling is ~1.6 tok/s regardless of the cache policy.",
            ),
            chat::Msg::user("what did large pages buy?"),
            chat::Msg::assistant(
                "Streaming bandwidth went 28→58 GB/s on a 30GB footprint — TLB pressure was the wall, not DRAM.",
            ),
        ];
        app.downloads.insert(
            "Qwen/Qwen3-4B-GGUF::qwen3-4b-q4_k_m.gguf".into(),
            models::DownloadProgress {
                id: "Qwen/Qwen3-4B-GGUF::qwen3-4b-q4_k_m.gguf".into(),
                file: "qwen3-4b-q4_k_m.gguf".into(),
                downloaded: 1_900_000_000,
                total: 2_500_000_000,
                status: "downloading".into(),
                dest: String::new(),
                error: None,
            },
        );
        app.catalog_open = true;
        app.catalog = vec![models::CatalogModel {
            name: "Qwen3 4B".into(),
            repo: "Qwen/Qwen3-4B-GGUF".into(),
            arch: "qwen3".into(),
            params_b: 4.0,
            note: "strong small dense".into(),
            moe: false,
            files: vec!["qwen3-4b-q4_k_m.gguf".into(), "qwen3-4b-q5_k_m.gguf".into()],
            est_q4_gb: 2.5,
            fit: "comfortable".into(),
        }];
        let mut h = Harness::with(
            Setup::new().size(1180, 800).theme(crate::theme::dark()),
            app,
        );
        h.assert_snapshot("shell_ready");
    }

    #[test]
    fn shell_light_snapshot() {
        let mut app = fixture_app();
        app.local_models = vec![model("D:\\models\\a.gguf", "a.gguf", 1, "qwen3", "chatml")];
        let mut h = Harness::with(
            Setup::new().size(1180, 800).theme(crate::theme::light()),
            app,
        );
        h.assert_snapshot("shell_light");
    }

    #[test]
    fn shell_rail_snapshot() {
        let app = fixture_app();
        let mut h = Harness::with(
            Setup::new().size(820, 640).theme(crate::theme::dark()),
            app,
        );
        h.assert_snapshot("shell_rail");
    }
}

