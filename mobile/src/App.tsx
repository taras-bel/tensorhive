import { createSignal, For, Show, onMount, onCleanup, createEffect } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

// ---------- types ----------

type LocalModel = { path: string; name: string; size_bytes: number; arch: string; template: string; incomplete?: string };
type CatalogModel = {
  name: string; repo: string; arch: string; params_b: number; note: string;
  moe: boolean; files: string[]; est_q4_gb: number; fit: string;
};
type DownloadProgress = {
  id: string; file: string; downloaded: number; total: number;
  status: string; dest: string; error: string | null;
};
type EngineStatus = {
  state: string; model: string | null; arch: string | null; port: number; detail: string;
};
type Msg = { role: "user" | "assistant" | "system"; content: string };
type Convo = { id: string; title: string; messages: Msg[] };

// ---------- chat templates per architecture ----------

function renderChat(template: string, messages: Msg[]): { prompt: string; stop: string[] } {
  const sys = messages.filter((m) => m.role === "system").map((m) => m.content).join("\n");
  const turns = messages.filter((m) => m.role !== "system");

  if (template === "chatml") {
    let s = sys ? `<|im_start|>system\n${sys}<|im_end|>\n` : "";
    for (const m of turns) s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
    s += "<|im_start|>assistant\n";
    return { prompt: s, stop: ["<|im_end|>"] };
  }

  if (template === "llama3") {
    // llama-3.x header format; BOS is added by the engine.
    let s = "";
    if (sys) s += `<|start_header_id|>system<|end_header_id|>\n\n${sys}<|eot_id|>`;
    for (const m of turns)
      s += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`;
    s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return { prompt: s, stop: ["<|eot_id|>"] };
  }

  if (template === "gemma") {
    // gemma has no system role — fold it into the first user turn.
    let s = "";
    let sysPending = sys;
    for (const m of turns) {
      const role = m.role === "assistant" ? "model" : "user";
      const content = sysPending && role === "user" ? `${sysPending}\n\n${m.content}` : m.content;
      if (role === "user") sysPending = "";
      s += `<start_of_turn>${role}\n${content}<end_of_turn>\n`;
    }
    s += "<start_of_turn>model\n";
    return { prompt: s, stop: ["<end_of_turn>"] };
  }

  if (template === "mistral") {
    let s = "";
    let prefix = sys ? sys + " " : "";
    for (const m of turns) {
      if (m.role === "user") {
        s += `[INST] ${prefix}${m.content} [/INST]`;
        prefix = "";
      } else {
        s += ` ${m.content} </s>`;
      }
    }
    return { prompt: s, stop: [] };
  }

  // plain fallback
  let s = sys ? sys + "\n" : "";
  for (const m of turns) s += (m.role === "user" ? "User: " : "Assistant: ") + m.content + "\n";
  s += "Assistant: ";
  return { prompt: s, stop: [] };
}

// ---------- streaming client ----------

async function streamCompletion(
  port: number,
  prompt: string,
  stop: string[],
  onToken: (t: string) => void,
  signal: AbortSignal,
): Promise<void> {
  const resp = await fetch(`http://127.0.0.1:${port}/v1/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      stream: true,
      max_tokens: 512,
      temperature: 0.7,
      top_p: 0.9,
      stop,
    }),
    signal,
  });
  if (!resp.ok || !resp.body) throw new Error("engine HTTP " + resp.status);
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6);
        if (data === "[DONE]") return;
        try {
          const j = JSON.parse(data);
          const t = j.choices?.[0]?.text ?? j.choices?.[0]?.delta?.content ?? "";
          if (t) onToken(t);
        } catch { /* partial frame — ignore */ }
      }
    }
  }
}

// ---------- app ----------

const fmtGb = (b: number) => (b / 1e9).toFixed(1) + " GB";
const shortName = (p: string) => p.split(/[\\/]/).pop() ?? p;

export default function App() {
  const [engine, setEngine] = createSignal<EngineStatus>({
    state: "idle", model: null, arch: null, port: 8489, detail: "",
  });
  const [localModels, setLocalModels] = createSignal<LocalModel[]>([]);
  const [catalog, setCatalog] = createSignal<CatalogModel[]>([]);
  const [downloads, setDownloads] = createSignal<Record<string, DownloadProgress>>({});
  const [quantChoice, setQuantChoice] = createSignal<Record<string, string>>({});
  const [catalogOpen, setCatalogOpen] = createSignal(false);

  const [convos, setConvos] = createSignal<Convo[]>([{ id: "c1", title: "New chat", messages: [] }]);
  const [activeId, setActiveId] = createSignal("c1");
  const [input, setInput] = createSignal("");
  const [generating, setGenerating] = createSignal(false);

  let abortCtrl: AbortController | undefined;
  let chatEndRef: HTMLDivElement | undefined;

  const active = () => convos().find((c) => c.id === activeId());

  // persist conversations locally
  createEffect(() => {
    try { localStorage.setItem("th-convos", JSON.stringify(convos())); } catch {}
  });

  onMount(async () => {
    try {
      const saved = localStorage.getItem("th-convos");
      if (saved) {
        const arr = JSON.parse(saved);
        if (Array.isArray(arr) && arr.length) {
          setConvos(arr);
          setActiveId(arr[0].id);
        }
      }
    } catch {}

    const u1 = await listen<EngineStatus>("engine-status", (e) => setEngine(e.payload));
    const u2 = await listen<DownloadProgress>("download-progress", (e) => {
      setDownloads((d) => ({ ...d, [e.payload.id]: e.payload }));
      if (e.payload.status === "done") refreshModels();
    });
    onCleanup(() => { u1(); u2(); });

    // pick up an engine that may already be running
    try {
      const st = await invoke<EngineStatus>("engine_status");
      setEngine(st);
    } catch {}
    refreshModels();
    refreshCatalog();
  });

  async function refreshModels() {
    try { setLocalModels(await invoke<LocalModel[]>("scan_models")); } catch (e) { console.error(e); }
  }

  async function refreshCatalog() {
    try { setCatalog(await invoke<CatalogModel[]>("hf_catalog")); } catch (e) { console.error(e); }
  }

  async function downloadModel(repo: string) {
    const file = quantChoice()[repo] ?? "";
    if (!file) return;
    try { await invoke("download_model", { repo, file }); } catch (e) { console.error(e); }
  }

  async function loadModel(m: LocalModel) {
    if (engine().state === "loading") return;
    if (m.incomplete) {
      // A fragment of a split set is not a model — the engine cannot tell
      // the difference and would silently run on missing tensors.
      console.error(`refusing to load incomplete split set: ${m.name} (${m.incomplete})`);
      return;
    }
    try {
      await invoke("load_engine_model", { path: m.path, arch: m.template + "|" + m.arch });
    } catch (e) {
      console.error(e);
    }
  }

  async function unload() {
    try { await invoke("unload_engine"); } catch {}
  }

  function updateActive(fn: (c: Convo) => Convo) {
    setConvos((cs) => cs.map((c) => (c.id === activeId() ? fn(c) : c)));
  }

  function newChat() {
    const id = "c" + Date.now();
    setConvos((cs) => [{ id, title: "New chat", messages: [] }, ...cs]);
    setActiveId(id);
  }

  async function send() {
    const text = input().trim();
    if (!text || generating() || engine().state !== "ready") return;
    setInput("");
    const c = active();
    if (!c) return;
    const userMsg: Msg = { role: "user", content: text };
    const asstMsg: Msg = { role: "assistant", content: "" };
    updateActive((cv) => ({
      ...cv,
      title: cv.messages.length === 0 ? text.slice(0, 40) : cv.title,
      messages: [...cv.messages, userMsg, asstMsg],
    }));
    setGenerating(true);
    abortCtrl = new AbortController();

    const history = [...c.messages, userMsg];
    const tmpl = (engine().arch ?? "").split("|")[0] || "plain"; const { prompt, stop } = renderChat(tmpl, history);
    try {
      await streamCompletion(engine().port, prompt, stop, (tok) => {
        updateActive((cv) => {
          const msgs = [...cv.messages];
          const last = msgs[msgs.length - 1];
          if (last?.role === "assistant") {
            msgs[msgs.length - 1] = { ...last, content: last.content + tok };
          }
          return { ...cv, messages: msgs };
        });
        chatEndRef?.scrollIntoView({ behavior: "smooth", block: "end" });
      }, abortCtrl.signal);
    } catch (e) {
      if (!abortCtrl.signal.aborted) {
        updateActive((cv) => {
          const msgs = [...cv.messages];
          const last = msgs[msgs.length - 1];
          if (last?.role === "assistant") {
            msgs[msgs.length - 1] = { ...last, content: last.content + `\n[error: ${e}]` };
          }
          return { ...cv, messages: msgs };
        });
      }
    }
    setGenerating(false);
  }

  function stopGen() {
    abortCtrl?.abort();
    setGenerating(false);
  }

  function fitTag(fit: string) {
    if (fit.startsWith("comfortable")) return "fit ok";
    if (fit.startsWith("tight")) return "fit tight";
    return "fit disk";
  }

  const stateLabel = () => {
    const e = engine();
    if (e.state === "ready") return shortName(e.model ?? "");
    if (e.state === "loading") return "loading…";
    if (e.state === "error") return "engine error";
    return "no model";
  };

  return (
    <div class="shell">
      <aside class="sidebar">
        <div class="brand">
          <span class="logo">TensorHive</span>
          <button class="newchat" onClick={newChat}>+ new chat</button>
        </div>

        <div class="convos">
          <For each={convos()}>
            {(c) => (
              <div
                class={c.id === activeId() ? "convo sel" : "convo"}
                onClick={() => setActiveId(c.id)}
              >
                {c.title || "New chat"}
              </div>
            )}
          </For>
        </div>

        <div class="side-section">
          <div class="side-head">Models</div>
          <Show when={localModels().length > 0} fallback={<div class="dim small">no local .gguf yet — download below</div>}>
            <For each={localModels()}>
              {(m) => {
                const isActive = () => engine().model === m.path;
                return (
                  <div
                    class={isActive() ? "model sel" : "model"}
                    onClick={() => loadModel(m)}
                    title={m.path}
                  >
                    <div class="model-name">{m.name}</div>
                    <div class="model-meta">
                      {fmtGb(m.size_bytes)} · {m.arch}
                      <Show when={isActive()}> · loaded</Show>
                      <Show when={m.incomplete}>
                        <span style="color: #e07070"> · incomplete ({m.incomplete}) — finish the download first</span>
                      </Show>
                    </div>
                  </div>
                );
              }}
            </For>
          </Show>
        </div>

        <Show when={Object.keys(downloads()).length > 0}>
          <div class="side-section">
            <div class="side-head">Downloads</div>
            <For each={Object.values(downloads())}>
              {(d) => (
                <div class="dl">
                  <div class="model-name">{d.file}</div>
                  <div class="bar">
                    <div class="barfill" style={{ width: (d.total > 0 ? (100 * d.downloaded / d.total) : 0) + "%" }} />
                  </div>
                  <div class="dim small">
                    {d.status}{d.error ? ": " + d.error : ""} — {fmtGb(d.downloaded)} / {d.total > 0 ? fmtGb(d.total) : "?"}
                  </div>
                </div>
              )}
            </For>
          </div>
        </Show>

        <div class="side-section grow">
          <div class="side-head clickable" onClick={() => setCatalogOpen(!catalogOpen())}>
            HuggingFace catalog {catalogOpen() ? "▲" : "▼"}
          </div>
          <Show when={catalogOpen()}>
            <Show when={catalog().length > 0} fallback={<div class="dim small">loading…</div>}>
              <div class="catlist">
                <For each={catalog()}>
                  {(c) => (
                    <div class="cat">
                      <div class="cat-top">
                        <span class="model-name">{c.name}</span>
                        <span class={fitTag(c.fit)}>{c.fit === "comfortable" ? "fits" : c.fit === "tight" ? "tight" : "disk-tier"}</span>
                      </div>
                      <div class="dim small">{c.arch} · ~{c.est_q4_gb.toFixed(1)} GB</div>
                      <div class="cat-row">
                        <select
                          value={quantChoice()[c.repo] ?? c.files[0] ?? ""}
                          onChange={(e) => setQuantChoice((q) => ({ ...q, [c.repo]: e.currentTarget.value }))}
                        >
                          <For each={c.files}>{(f) => <option value={f}>{f}</option>}</For>
                        </select>
                        <button class="dlbtn" disabled={c.files.length === 0} onClick={() => downloadModel(c.repo)}>
                          get
                        </button>
                      </div>
                    </div>
                  )}
                </For>
              </div>
            </Show>
          </Show>
        </div>
      </aside>

      <main class="main">
        <div class="topbar">
          <div class="topmodel">
            <span class={"dot " + engine().state} />
            <span class="topname">{stateLabel()}</span>
            <Show when={engine().detail}>
              <span class="dim small"> — {engine().detail}</span>
            </Show>
          </div>
          <Show when={engine().state === "ready" || engine().state === "loading"}>
            <button class="unload" onClick={unload}>unload</button>
          </Show>
        </div>

        <div class="chat">
          <Show
            when={active() && active()!.messages.length > 0}
            fallback={
              <div class="empty-chat">
                <div class="empty-title">TensorHive</div>
                <div class="dim">
                  {engine().state === "ready"
                    ? "model loaded — ask anything"
                    : "pick a model on the left to load it, or download one from the HuggingFace catalog"}
                </div>
              </div>
            }
          >
            <For each={active()!.messages}>
              {(m) => (
                <div class={"msg " + m.role}>
                  <div class="bubble">{m.content || (generating() ? "…" : "")}</div>
                </div>
              )}
            </For>
            <div ref={chatEndRef} />
          </Show>
        </div>

        <div class="composer">
          <textarea
            value={input()}
            onInput={(e) => setInput(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
            placeholder={engine().state === "ready" ? "message…  (enter to send)" : "load a model first"}
            disabled={engine().state !== "ready"}
            rows={2}
          />
          <Show when={!generating()} fallback={<button class="stopbtn" onClick={stopGen}>stop</button>}>
            <button
              class="sendbtn"
              disabled={!input().trim() || engine().state !== "ready"}
              onClick={send}
            >
              send
            </button>
          </Show>
        </div>
      </main>
    </div>
  );
}
