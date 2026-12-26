/*
 * dp - big model manager for dashy's settings: list, download, compile, use, delete.
 *
 * Not part of the dashy-web build (app.js is minified and vendored). app.js renders the dp_dev_big_model setting as a
 * read-only text item; this takes its place as soon as it appears. Same list and buttons as the tici UI's
 * selfdrive/ui/layouts/settings/big_model.py. Strings come from the dragonpilot .po files through window.tr.
 */
(function () {
  "use strict";
  const KEY = "dp_dev_big_model";
  const POLL_MS = 1000;
  const tr = (s) => (window.tr ? window.tr(s) : s);

  const BUTTONS = {
    download: ["Download", "primary"], resume: ["Resume", "primary"], compile: ["Compile", "primary"], recompile: ["Recompile", ""],
    select: ["Use", "primary"], delete: ["Delete", "danger"], cancel: ["Cancel", ""],
  };
  const REQUESTS = { resume: "download", recompile: "compile" };
  const STATES = {
    none: ["Not downloaded", ""], partial: ["Download paused", "warn"], starting: ["Starting", "busy"], downloading: ["Downloading", "busy"],
    verifying: ["Checking the download", "busy"], downloaded: ["Downloaded, not compiled", "warn"],
    waiting_egpu: ["Downloaded, compiles once the eGPU is connected", "warn"], compiling: ["Compiling", "busy"], installing: ["Installing", "busy"],
    stale: ["Compile again, openpilot was updated", "warn"], ready: ["Ready", "good"],
  };
  const STAGES = {
    prepare: "preparing the compiler", power: "waiting for the eGPU to power up", load: "reading the model", compile: "building the GPU kernels", capture: "building the GPU kernels",
    save: "saving", verify: "checking the result", done: "done",
  };

  const style = document.createElement("style");
  style.textContent = `
.bm{margin-top:.5rem;display:flex;flex-direction:column;gap:.5rem}
.bm-note{font-size:.8rem;padding:.5rem .75rem;border-radius:.5rem;background:color-mix(in oklab,var(--color-base-content) 7%,transparent)}
.bm-row{padding:.75rem;border-radius:.5rem;background:color-mix(in oklab,var(--color-base-content) 5%,transparent);border-left:4px solid transparent}
.bm-row.on{border-left-color:var(--color-success)}
.bm-name{font-weight:600;overflow-wrap:anywhere}
.bm-meta{font-size:.75rem;opacity:.7}
.bm-state{font-size:.8rem;overflow-wrap:anywhere}
.bm .good{color:var(--color-success)}.bm .warn{color:#e08a00}.bm .busy{color:var(--color-info)}.bm .bad{color:var(--color-error)}
.bm-bar{height:6px;border-radius:3px;margin-top:.4rem;background:color-mix(in oklab,var(--color-base-content) 15%,transparent);overflow:hidden}
.bm-bar>div{height:100%;background:var(--color-primary);transition:width .5s}
.bm-btns{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.6rem}
.bm-btn{min-height:44px;min-width:76px;padding:0 .9rem;border-radius:.5rem;font-size:.85rem;cursor:pointer;color:inherit;border:1px solid color-mix(in oklab,var(--color-base-content) 25%,transparent);background:transparent}
.bm-btn.primary{background:var(--color-primary);color:var(--color-primary-content);border-color:transparent}
.bm-btn.danger{color:var(--color-error);border-color:var(--color-error)}
.bm-btn:disabled{opacity:.35;cursor:not-allowed}
.bm-btn:focus-visible{outline:2px solid var(--color-info);outline-offset:2px}`;
  document.head.appendChild(style);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function stateText(row) {
    if (row.error) return [tr("Failed: {}").replace("{}", row.error), "bad"];
    const [text, kind] = STATES[row.state] || [row.state, ""];
    const parts = [tr(text)];
    if (row.text) parts.push(tr(STAGES[row.text] || row.text));
    if (row.progress != null) parts.push(`${row.progress}%`);
    if (row.speed) parts.push(`${row.speed} MB/s`);
    if (row.state === "ready" && row.run_ms) parts.push(`${Math.round(row.run_ms)} ms`);
    return [parts.join(" | "), kind];
  }

  function metaText(row) {
    if (row.small) return tr("Runs on the comma itself, no eGPU");
    const parts = [];
    if (row.size) parts.push(`${(row.size / 1e9).toFixed(1)} GB`);
    if (row.date) parts.push(row.date.slice(0, 10));
    if (row.builtin) parts.push(tr("comes with openpilot"));
    if (row.recommended) parts.push(tr("recommended"));
    if (row.preview) parts.push(tr("preview"));
    return parts.join(" | ");
  }

  function note(data) {
    if (!data.offroad) return [tr("Park the car and turn it off to change the big model."), "warn"];
    if (data.list_error) return [tr("The model list could not be updated, check the internet connection."), "warn"];
    if (data.egpu && !data.powered) return [tr("The eGPU has no power. Check its 12 V supply; compiling starts by itself once it has."), "warn"];
    if (data.waiting && !data.egpu) return [tr("Connect the eGPU to compile the downloaded model. The next one can be downloaded after that."), "warn"];
    if (!data.egpu) return [tr("No eGPU found. Models can be downloaded, compiling starts once it is connected and has power."), "warn"];
    return [tr("eGPU connected. A change applies from the next drive."), "good"];
  }

  class Manager {
    constructor(root) {
      this.root = root;
      this.shown = "";
      this.failed = "";
      this.poll();
    }

    async poll() {
      if (!this.root.isConnected) return;  // the settings were closed or drawn again
      if (!document.hidden) await this.update();
      setTimeout(() => this.poll(), POLL_MS);
    }

    async update() {
      try {
        const data = await window.Api.get("/api/big_models");
        const key = JSON.stringify([data, this.failed]);
        if (key !== this.shown) {  // redrawing without a change would take the focus and swallow taps
          this.shown = key;
          this.draw(data);
        }
      } catch (e) {
        console.warn("[bigmodel] update failed:", e);
      }
    }

    async act(action, row) {
      if (action === "delete" && !confirm(tr("Delete {}? To use it again, it has to be downloaded and compiled again.").replace("{}", row.name))) return;
      if (row.alpamayo && (action === "download" || action === "resume") &&
          !confirm(tr("NVIDIA Alpamayo needs a Radeon RX 9060 or 9060 XT (gfx1200) and about 7 GB of free space. It was tuned on the comma four camera. Once picked with Use, it drives. Download it?"))) return;
      try {
        await window.Api.post("/api/big_models", { action: REQUESTS[action] || action, id: row.id });
        this.failed = "";
      } catch (e) {
        this.failed = String((e && e.message) || e);
      }
      await this.update();
    }

    allowed(action, row, data) {
      if (!data.offroad) return false;
      if (action === "download" || action === "resume") return !data.busy && !data.waiting;  // one at a time, until it is compiled
      if (action === "compile" || action === "recompile") return !data.busy;
      return !(action === "select" && row.selected);
    }

    draw(data) {
      const focused = document.activeElement && this.root.contains(document.activeElement) ? document.activeElement.dataset.bm : null;
      const small = { id: "", name: tr("Built-in small model"), small: true, selected: !data.selected, actions: ["select"], state: "ready" };
      const nodes = [];
      const [text, kind] = this.failed ? [tr("Failed: {}").replace("{}", this.failed), "bad"] : note(data);
      nodes.push(el("div", `bm-note ${kind}`, text));
      const refresh = el("button", "bm-btn", tr("Refresh List"));
      refresh.dataset.bm = "refresh";
      refresh.disabled = !data.offroad;
      refresh.addEventListener("click", () => this.act("refresh", { id: "" }));
      nodes.push(refresh);
      for (const row of [small, ...data.models]) {
        const box = el("div", `bm-row${row.selected ? " on" : ""}`);
        box.appendChild(el("div", "bm-name", row.name + (row.selected ? "  ✓" : "")));
        box.appendChild(el("div", "bm-meta", metaText(row)));
        if (!row.small) {
          const [state, stateKind] = stateText(row);
          box.appendChild(el("div", `bm-state ${stateKind}`, state));
        }
        if (row.progress != null) {
          const bar = el("div", "bm-bar"), fill = el("div");
          fill.style.width = `${Math.min(row.progress, 100)}%`;
          bar.appendChild(fill);
          box.appendChild(bar);
        }
        const buttons = el("div", "bm-btns");
        for (const action of row.actions) {
          const [label, look] = BUTTONS[action];
          const button = el("button", `bm-btn ${look}`, action === "select" && row.selected ? tr("In use") : tr(label));
          button.dataset.bm = `${action}:${row.id}`;
          button.disabled = !this.allowed(action, row, data);
          button.addEventListener("click", () => { button.disabled = true; this.act(action, row).then(() => { this.shown = ""; }); });
          buttons.appendChild(button);
        }
        box.appendChild(buttons);
        nodes.push(box);
      }
      this.root.replaceChildren(...nodes);
      if (focused) {
        const again = this.root.querySelector(`[data-bm="${CSS.escape(focused)}"]`);
        if (again) again.focus({ preventScroll: true });
      }
    }
  }

  function mount() {
    document.querySelectorAll(`pre[data-param="${KEY}"]`).forEach((pre) => {
      const root = el("div", "bm");
      pre.replaceWith(root);
      new Manager(root);
    });
  }
  new MutationObserver(mount).observe(document.documentElement, { childList: true, subtree: true });
  mount();
})();
