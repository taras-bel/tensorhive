import { createSignal, For, Show, onMount, onCleanup } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

type Line = { line: string; kind: string };

const ACTIONS = ["generate", "bench", "info"];

export default function App() {
  const [model, setModel] = createSignal("/sdcard/Download/stories15M-q4_0.gguf");
  const [action, setAction] = createSignal("generate");
  const [prompt, setPrompt] = createSignal("Once upon a time");
  const [maxTokens, setMaxTokens] = createSignal(64);
  const [temp, setTemp] = createSignal(0.8);
  const [topK, setTopK] = createSignal(40);
  const [topP, setTopP] = createSignal(0.95);
  const [ctx, setCtx] = createSignal(512);
  const [cacheMb, setCacheMb] = createSignal(256);
  const [threads, setThreads] = createSignal(0);
  const [kvInt8, setKvInt8] = createSignal(false);
  const [speculative, setSpeculative] = createSignal(false);
  const [prefetch, setPrefetch] = createSignal(1);
  const [device, setDevice] = createSignal("auto");
  const [noBos, setNoBos] = createSignal(false);

  const [running, setRunning] = createSignal(false);
  const [status, setStatus] = createSignal("idle");
  const [lines, setLines] = createSignal<Line[]>([]);
  const [exportPath, setExportPath] = createSignal("");

  let unlisten: (() => void) | undefined;
  onMount(async () => {
    const u1 = await listen<Line>("job-line", (e) => setLines((l) => [...l, e.payload]));
    const u2 = await listen<string>("job-status", (e) => setStatus(e.payload));
    const u3 = await listen<string>("job-finished", (e) => {
      setRunning(false);
      setStatus(e.payload ? "error: " + e.payload : "finished");
    });
    unlisten = () => { u1(); u2(); u3(); };
  });
  onCleanup(() => unlisten?.());

  async function start() {
    setLines([]);
    setExportPath("");
    setRunning(true);
    setStatus("starting...");
    try {
      await invoke("start_job", {
        cfg: {
          model: model(),
          action: action(),
          prompt: prompt(),
          maxTokens: maxTokens(),
          temp: temp(),
          topK: topK(),
          topP: topP(),
          ctx: ctx(),
          cacheMb: cacheMb(),
          threads: threads(),
          kvInt8: kvInt8(),
          speculative: speculative(),
          prefetch: prefetch(),
          device: device(),
          noBos: noBos(),
        },
      });
    } catch (e) {
      setRunning(false);
      setStatus("error: " + String(e));
    }
  }

  async function stop() {
    await invoke("stop_job");
    setStatus("stopping...");
  }

  async function exportLog() {
    const text = lines().map((l) => l.line).join("\n");
    const path = await invoke<string>("export_log", { text });
    setExportPath(path);
  }

  return (
    <main>
      <header>
        <h1>TensorHive</h1>
        <p class="sub">GGUF engine · RAM/SSD experts</p>
      </header>

      <section class="card">
        <label>Model path (GGUF)
          <input value={model()} onInput={(e) => setModel(e.currentTarget.value)}
            autocapitalize="off" spellcheck={false} />
        </label>
        <div class="chips">
          <For each={ACTIONS}>
            {(a) => (
              <button class={action() === a ? "chip on" : "chip"} onClick={() => setAction(a)}>{a}</button>
            )}
          </For>
        </div>
        <Show when={action() !== "info"}>
          <label>Prompt
            <input value={prompt()} onInput={(e) => setPrompt(e.currentTarget.value)}
              autocapitalize="off" spellcheck={false} />
          </label>
          <div class="row">
            <label>Max tokens
              <input type="number" min="1" value={maxTokens()}
                onInput={(e) => setMaxTokens(+e.currentTarget.value || 64)} />
            </label>
            <label>Context
              <input type="number" min="16" value={ctx()}
                onInput={(e) => setCtx(+e.currentTarget.value || 512)} />
            </label>
          </div>
          <div class="row">
            <label>Temp
              <input type="number" step="0.05" value={temp()}
                onInput={(e) => setTemp(+e.currentTarget.value)} />
            </label>
            <label>Top-k
              <input type="number" min="0" value={topK()}
                onInput={(e) => setTopK(+e.currentTarget.value || 40)} />
            </label>
            <label>Top-p
              <input type="number" step="0.01" value={topP()}
                onInput={(e) => setTopP(+e.currentTarget.value)} />
            </label>
          </div>
        </Show>
        <div class="row">
          <label>Prefetch layers
            <input type="number" min="0" value={prefetch()}
              onInput={(e) => setPrefetch(+e.currentTarget.value || 0)} />
          </label>
          <label>Expert cache MB
            <input type="number" min="0" value={cacheMb()}
              onInput={(e) => setCacheMb(+e.currentTarget.value || 0)} />
          </label>
          <label>Threads (0 = auto)
            <input type="number" min="0" value={threads()}
              onInput={(e) => setThreads(+e.currentTarget.value || 0)} />
          </label>
          <label>Device
            <select value={device()} onChange={(e) => setDevice(e.currentTarget.value)}>
              <option value="auto">auto</option>
              <option value="cpu">cpu</option>
              <option value="cuda">cuda</option>
              <option value="opencl">opencl</option>
            </select>
          </label>
        </div>
        <div class="row checks">
          <label><input type="checkbox" checked={kvInt8()} onChange={(e) => setKvInt8(e.currentTarget.checked)} /> int8 KV</label>
          <label><input type="checkbox" checked={noBos()} onChange={(e) => setNoBos(e.currentTarget.checked)} /> no BOS</label>
          <label><input type="checkbox" checked={speculative()} onChange={(e) => setSpeculative(e.currentTarget.checked)} /> speculative</label>
        </div>
        <div class="row">
          <button class="primary" disabled={running() || !model()} onClick={start}>Run</button>
          <button disabled={!running()} onClick={stop}>Stop</button>
        </div>
        <p class="status">status: {status()}</p>
      </section>

      <section class="card">
        <div class="row between">
          <h2>Output ({lines().length})</h2>
          <button disabled={lines().length === 0} onClick={exportLog}>Export</button>
        </div>
        <Show when={exportPath()}><p class="path">{exportPath()}</p></Show>
        <Show when={lines().length > 0} fallback={<p class="empty">Nothing yet.</p>}>
          <pre class="log">
            <For each={lines()}>{(l) => <span class={l.kind === "err" ? "err" : ""}>{l.line}{"\n"}</span>}</For>
          </pre>
        </Show>
      </section>

      <footer>The model stays on your device.</footer>
    </main>
  );
}
