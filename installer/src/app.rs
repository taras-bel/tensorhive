//! cpui wizard: welcome → options → progress → done. The install runs on
//! a worker thread; log lines stream back through a channel and the
//! summary through a shared slot (the channel can't carry it — it's not
//! a Log line).

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Mutex;

use cpui::{App, Ui, Waker};

use crate::install::{self, Log, Options, Summary};
use crate::theme;
use crate::widgets;

#[derive(PartialEq)]
enum Page {
    Welcome,
    Options,
    Progress,
    Done,
}

#[derive(Clone, Copy)]
enum Kind {
    Step,
    Ok,
    Warn,
    Err,
}

struct Line {
    text: String,
    kind: Kind,
}

static SUMMARY_SLOT: Mutex<Option<Summary>> = Mutex::new(None);

pub struct Installer {
    page: Page,
    dir: String,
    grant_lp: bool,
    shortcuts: bool,
    add_path: bool,
    fetch_tools: bool,
    lines: Vec<Line>,
    rx: Option<Receiver<Log>>,
    waker: Option<Waker>,
}

impl Installer {
    pub fn new() -> Self {
        let dir = std::env::var_os("LOCALAPPDATA")
            .map(|p| PathBuf::from(p).join("Programs").join("TensorHive"))
            .unwrap_or_else(|| PathBuf::from("C:\\TensorHive"));
        Self {
            page: Page::Welcome,
            dir: dir.display().to_string(),
            grant_lp: true,
            shortcuts: true,
            add_path: true,
            fetch_tools: false,
            lines: Vec::new(),
            rx: None,
            waker: None,
        }
    }

    fn start_install(&mut self, ui: &mut Ui<'_>) {
        self.page = Page::Progress;
        self.lines.clear();
        let opts = Options {
            dir: PathBuf::from(self.dir.trim()),
            grant_large_pages: self.grant_lp,
            shortcuts: self.shortcuts,
            add_to_path: self.add_path,
            fetch_tools: self.fetch_tools,
        };
        let (tx, rx) = channel::<Log>();
        self.rx = Some(rx);
        let w = self.waker.clone().or_else(|| Some(ui.waker()));
        std::thread::spawn(move || {
            let w2 = w.clone();
            let summary = install::run(&opts, &mut |l| {
                if tx.send(l).is_err() {
                    return;
                }
                if let Some(w) = &w2 {
                    w.wake();
                }
            });
            *SUMMARY_SLOT.lock().unwrap() = Some(summary);
            // channel drops here → receiver sees Disconnected after drain
            if let Some(w) = &w {
                w.wake();
            }
        });
    }

    fn drain(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.rx {
            loop {
                match rx.try_recv() {
                    Ok(l) => {
                        let (text, kind) = match l {
                            Log::Step(s) => (s.to_string(), Kind::Step),
                            Log::Ok(s) => (s, Kind::Ok),
                            Log::Warn(s) => (s, Kind::Warn),
                            Log::Err(s) => (s, Kind::Err),
                        };
                        self.lines.push(Line { text, kind });
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        finished = true;
                        break;
                    }
                }
            }
        }
        if finished && self.page == Page::Progress {
            self.page = Page::Done;
        }
    }

}

impl App for Installer {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        if self.waker.is_none() {
            self.waker = Some(ui.waker());
        }
        self.drain();

        let t = ui.theme();
        let tk = theme::tokens(ui);
        ui.column().fill().bg(t.background).p(24).gap(16).children(|ui| {
            ui.row().gap(10).items_center().children(|ui| {
                widgets::logo(ui, 26.0);
                ui.text("TensorHive").text_size(19).font_bold().text_color(t.foreground);
                ui.text("установщик").text_size(13).text_color(tk.faint);
            });
            ui.row().w_fill().h(1).bg(t.border).children(|_| {});

            match self.page {
                Page::Welcome => self.welcome(ui),
                Page::Options => self.options(ui),
                Page::Progress => self.progress(ui),
                Page::Done => self.done(ui),
            }
        });
    }
}

impl Installer {
    fn welcome(&mut self, ui: &mut Ui<'_>) {
        let t = ui.theme();
        let tk = theme::tokens(ui);
        ui.column().fill().gap(14).children(|ui| {
            ui.text("GGUF-инференс с tiered-памятью")
                .text_size(15)
                .font_bold()
                .text_color(t.foreground);
            ui.text(
                "Одно нажатие: движок и оболочка распакуются куда скажете, \
                 ярлыки появятся в меню «Пуск» и на рабочем столе, PATH \
                 допишется, а право на large pages будет выдано системе \
                 за вас — UAC спросит один раз, действует после перезагрузки.",
            )
            .text_size(12.5)
            .text_color(t.muted_foreground)
            .line_height(19);
            ui.spacer();
            ui.row().w_fill().justify_end().children(|ui| {
                if ui.button("Далее").primary().clicked() {
                    self.page = Page::Options;
                }
            });
            let _ = tk;
        });
    }

    fn options(&mut self, ui: &mut Ui<'_>) {
        let t = ui.theme();
        let tk = theme::tokens(ui);
        ui.column().fill().gap(10).children(|ui| {
            ui.text("Куда ставим").text_size(13).font_bold().text_color(t.foreground);
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                ui.textarea(&mut self.dir).placeholder("папка установки").multiline(1).w_fill();
                if ui.button("Обзор…").clicked() {
                    if let Some(p) = crate::browse::pick_folder("Куда установить TensorHive") {
                        self.dir = p;
                    }
                }
            });
            ui.checkbox(&mut self.grant_lp, "Large pages: выдать SeLockMemoryPrivilege (UAC, нужна перезагрузка)");
            ui.checkbox(&mut self.shortcuts, "Ярлыки: меню «Пуск» и рабочий стол");
            ui.checkbox(&mut self.add_path, "Добавить папку в PATH пользователя");
            ui.checkbox(&mut self.fetch_tools, "Скачать tools/ и docs/ с GitHub (без git — нужна сеть)");
            ui.text("Бинарные файлы уже внутри установщика — сеть нужна только для последнего пункта.")
                .text_size(11)
                .text_color(tk.faint);
            ui.spacer();
            ui.row().w_fill().justify_end().gap(8).children(|ui| {
                if ui.button("Назад").clicked() {
                    self.page = Page::Welcome;
                }
                if ui.button("Установить").primary().clicked() {
                    self.start_install(ui);
                }
            });
        });
    }

    fn progress(&mut self, ui: &mut Ui<'_>) {
        let t = ui.theme();
        let tk = theme::tokens(ui);
        ui.column().fill().gap(10).children(|ui| {
            ui.text("Установка…").text_size(13).font_bold().text_color(t.foreground);
            ui.scroll().w_fill().h_fill().children(|ui| {
                ui.column().w_fill().bg(t.surface).rounded_md().p(12).gap(4).children(|ui| {
                    if self.lines.is_empty() {
                        ui.text("запуск…").text_size(12).text_color(tk.faint);
                    }
                    for l in &self.lines {
                        let (mark, col) = match l.kind {
                            Kind::Step => ("▸", tk.accent),
                            Kind::Ok => ("✓", tk.success),
                            Kind::Warn => ("!", tk.warning),
                            Kind::Err => ("✗", tk.danger),
                        };
                        ui.row().w_fill().gap(8).children(|ui| {
                            ui.text(mark).text_size(12).text_color(col).w(14);
                            ui.text(&l.text).text_size(12).text_color(t.foreground);
                        });
                    }
                });
            });
        });
    }

    fn done(&mut self, ui: &mut Ui<'_>) {
        let t = ui.theme();
        let tk = theme::tokens(ui);
        let (errors, granted) = {
            let g = SUMMARY_SLOT.lock().unwrap();
            g.as_ref().map(|s| (s.errors.len(), s.granted_privilege)).unwrap_or((0, false))
        };
        ui.column().fill().gap(10).children(|ui| {
            if errors == 0 {
                ui.text("Готово").text_size(15).font_bold().text_color(tk.success);
            } else {
                ui.text(format!("Готово с замечаниями: {errors}"))
                    .text_size(15)
                    .font_bold()
                    .text_color(tk.warning);
            }
            if granted {
                ui.column().w_fill().bg(t.surface).rounded_md().p(10).gap(4).children(|ui| {
                    ui.text("Large pages: право выдано.").text_size(12).font_bold().text_color(t.foreground);
                    ui.text("Оно войдёт в токен процессов только после перезагрузки или перелогина — ограничение Windows, не установщика. Проверка потом: whoami /priv | findstr LockMemory")
                        .text_size(11.5)
                        .text_color(t.muted_foreground)
                        .line_height(17);
                });
            }
            for l in self.lines.iter().rev().take(8) {
                ui.text(&l.text).text_size(11).text_color(tk.faint);
            }
            ui.spacer();
            let dir = self.dir.clone();
            ui.row().w_fill().justify_end().gap(8).children(|ui| {
                if ui.button("Открыть папку").clicked() {
                    let _ = std::process::Command::new("explorer").arg(&dir).spawn();
                }
                if ui.button("Запустить TensorHive").primary().clicked() {
                    let _ = std::process::Command::new(PathBuf::from(&dir).join("tensorhive-gui.exe")).spawn();
                }
            });
        });
    }
}
