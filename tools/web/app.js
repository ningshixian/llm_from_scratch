/* LLM Interview OS offline frontend workbench (vanilla JS, zero CDN deps). */

const DOMAIN_LABELS = {
  "01_primitives": "基础组件",
  "02_attention_arch": "注意力与架构",
  "03_posttrain_rl": "后训练与对齐",
  "04_systems_serving": "推理与分布式",
  "05_rag_agent_eval": "RAG、Agent 与评测",
  other: "其他",
};

const state = {
  view: "drill",
  filter: "",
  drills: [],
  handbook: [],
  whiteboard: [],
  experiments: [],
  drillIds: new Set(),

  activeDrillId: null,
  drillSavedCode: "",
  drillDirty: false,
  drillRefCode: "",
  drillRefVisible: false,

  activeHandbookPath: null,
  activeWbPath: null,
  activeWbDrillId: null,

  activeExpPath: null,
  expSavedContent: "",
  expEditable: false,
  expDirty: false,
  expMode: "preview",

  drillsPassed: 0,
  drillsTotal: 15,
};

const $ = (id) => document.getElementById(id);

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("is-show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("is-show"), 1900);
}

async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function highlightPythonLine(rawLine) {
  const tokens = [];
  const pattern = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|is|None|True|False|try|except|finally|raise|with|assert|pass|break|continue|lambda|yield|global|nonlocal|async|await)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g;
  let last = 0;
  let match;
  while ((match = pattern.exec(rawLine)) !== null) {
    if (match.index > last) {
      tokens.push(escapeHtml(rawLine.slice(last, match.index)));
    }
    const text = match[0];
    if (text.startsWith("#")) {
      tokens.push(`<span class="tok-com">${escapeHtml(text)}</span>`);
    } else if (text.startsWith('"') || text.startsWith("'")) {
      tokens.push(`<span class="tok-str">${escapeHtml(text)}</span>`);
    } else if (/^\d/.test(text)) {
      tokens.push(`<span class="tok-num">${escapeHtml(text)}</span>`);
    } else {
      tokens.push(`<span class="tok-kw">${escapeHtml(text)}</span>`);
    }
    last = pattern.lastIndex;
  }
  if (last < rawLine.length) {
    tokens.push(escapeHtml(rawLine.slice(last)));
  }
  return tokens.join("") || " ";
}

function renderCodeViewer(container, code) {
  const lines = String(code || "").split("\n");
  const rows = lines.map(
    (line, idx) =>
      `<div class="code-line"><span class="code-ln">${idx + 1}</span><span class="code-src">${highlightPythonLine(line)}</span></div>`
  );
  container.innerHTML = `<div class="code-table">${rows.join("")}</div>`;
}

function updateLineGutter(textarea, gutter) {
  const count = Math.max(1, textarea.value.split("\n").length);
  const nums = new Array(count);
  for (let i = 0; i < count; i += 1) nums[i] = i + 1;
  gutter.textContent = nums.join("\n");
}

function resolveRelativeRepoPath(basePath, href) {
  if (!href || /^https?:\/\//i.test(href) || href.startsWith("#")) return null;
  const cleanHref = href.split("#")[0];
  const baseParts = basePath.split("/");
  baseParts.pop();
  const relParts = cleanHref.split("/");
  const stack = [...baseParts];
  for (const part of relParts) {
    if (!part || part === ".") continue;
    if (part === "..") stack.pop();
    else stack.push(part);
  }
  return stack.join("/");
}

function renderInlineMarkdown(text, basePath) {
  const placeholders = [];
  const hold = (html) => {
    const key = `\u0000${placeholders.length}\u0000`;
    placeholders.push(html);
    return key;
  };

  let out = String(text);

  // Protect inline code first.
  out = out.replace(/`([^`]+)`/g, (_m, code) => {
    const trimmed = code.trim();
    if (state.drillIds.has(trimmed)) {
      return hold(
        `<button type="button" class="drill-inline-link" data-jump-drill="${escapeHtml(trimmed)}">${escapeHtml(trimmed)}</button>`
      );
    }
    return hold(`<code>${escapeHtml(code)}</code>`);
  });

  // Inline math $...$
  out = out.replace(/\$([^$\n]+)\$/g, (_m, expr) => {
    return hold(`<span class="math-inline">${escapeHtml(expr)}</span>`);
  });

  // Markdown links [label](href)
  out = out.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, label, href) => {
    const safeLabel = escapeHtml(label);
    const trimmedHref = href.trim();
    if (/^https?:\/\//i.test(trimmedHref)) {
      return hold(`<a href="${escapeHtml(trimmedHref)}" target="_blank" rel="noreferrer">${safeLabel}</a>`);
    }
    const resolved = resolveRelativeRepoPath(basePath, trimmedHref);
    if (resolved) {
      return hold(`<a href="#" data-repo-link="${escapeHtml(resolved)}">${safeLabel}</a>`);
    }
    return hold(safeLabel);
  });

  out = escapeHtml(out);
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");

  return out.replace(/\u0000(\d+)\u0000/g, (_m, idx) => placeholders[Number(idx)] || "");
}

function renderMarkdown(md, basePath) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block
    if (line.trim().startsWith("```")) {
      const lang = line.trim().slice(3).trim().toLowerCase();
      const buf = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        buf.push(lines[i]);
        i += 1;
      }
      i += 1;
      const body =
        lang === "python" || lang === "py"
          ? buf.map(highlightPythonLine).join("\n")
          : escapeHtml(buf.join("\n"));
      html.push(`<pre class="md-code"><code>${body}</code></pre>`);
      continue;
    }

    // Block math $$...$$
    if (line.trim().startsWith("$$")) {
      if (line.trim().endsWith("$$") && line.trim().length > 4) {
        html.push(`<div class="math-block">${escapeHtml(line.trim().slice(2, -2).trim())}</div>`);
        i += 1;
        continue;
      }
      const buf = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("$$")) {
        buf.push(lines[i]);
        i += 1;
      }
      i += 1;
      html.push(`<div class="math-block">${escapeHtml(buf.join("\n"))}</div>`);
      continue;
    }

    // Empty line
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^---+\s*$/.test(line.trim())) {
      html.push("<hr />");
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      html.push(`<h${level}>${renderInlineMarkdown(headingMatch[2], basePath)}</h${level}>`);
      i += 1;
      continue;
    }

    // Table
    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const parseRow = (r) =>
        r
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        rows.push(parseRow(lines[i]));
        i += 1;
      }
      const th = headers.map((h) => `<th>${renderInlineMarkdown(h, basePath)}</th>`).join("");
      const trs = rows
        .map((r) => `<tr>${r.map((c) => `<td>${renderInlineMarkdown(c, basePath)}</td>`).join("")}</tr>`)
        .join("");
      html.push(`<div class="table-scroll"><table><thead><tr>${th}</tr></thead><tbody>${trs}</tbody></table></div>`);
      continue;
    }

    // Blockquote
    if (line.trim().startsWith(">")) {
      const buf = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        buf.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      html.push(`<blockquote><p>${renderInlineMarkdown(buf.join(" "), basePath)}</p></blockquote>`);
      continue;
    }

    // Lists
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\.\s+/.test(line);
      const tag = ordered ? "ol" : "ul";
      const items = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""), basePath)}</li>`);
        i += 1;
      }
      html.push(`<${tag}>${items.join("")}</${tag}>`);
      continue;
    }

    // Paragraph
    const pBuf = [line.trim()];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trim().startsWith("#") &&
      !lines[i].trim().startsWith("```") &&
      !lines[i].trim().startsWith(">") &&
      !lines[i].trim().startsWith("$$") &&
      !/^---+\s*$/.test(lines[i].trim()) &&
      !/^\s*([-*]|\d+\.)\s+/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1]))
    ) {
      pBuf.push(lines[i].trim());
      i += 1;
    }
    html.push(`<p>${renderInlineMarkdown(pBuf.join(" "), basePath)}</p>`);
  }

  return html.join("\n");
}

function updateGlobalProgress() {
  $("global-progress").textContent = `已通过 ${state.drillsPassed} / ${state.drillsTotal}`;
}

function closeDrawer() {
  $("sidebar").classList.remove("is-open");
  $("drawer-backdrop").classList.remove("is-open");
  $("drawer-toggle").setAttribute("aria-expanded", "false");
}

function toggleDrawer() {
  const open = $("sidebar").classList.toggle("is-open");
  $("drawer-backdrop").classList.toggle("is-open", open);
  $("drawer-toggle").setAttribute("aria-expanded", String(open));
}

function renderSidebar() {
  const list = $("sidebar-list");
  const q = state.filter.trim().toLowerCase();

  if (state.view === "drill") {
    const groups = new Map();
    for (const item of state.drills) {
      if (q && !`${item.id} ${item.title} ${item.domain}`.toLowerCase().includes(q)) continue;
      if (!groups.has(item.domain)) groups.set(item.domain, []);
      groups.get(item.domain).push(item);
    }
    list.innerHTML = Array.from(groups.entries())
      .map(([domain, items]) => {
        const rows = items
          .map((item) => {
            const passed = Boolean(item.progress && item.progress.passed);
            const active = item.id === state.activeDrillId ? "is-active" : "";
            const status = passed ? `通过(${item.progress.pass_count || 1})` : "待练";
            return `
              <button type="button" class="nav-item ${active}" data-drill-id="${escapeHtml(item.id)}">
                <span class="nav-item-main">
                  <span class="nav-item-title">${escapeHtml(item.title)}</span>
                  <span class="nav-item-sub">${escapeHtml(item.id)}</span>
                </span>
                <span class="nav-status ${passed ? "is-pass" : "is-todo"}">${status}</span>
              </button>`;
          })
          .join("");
        return `<div class="nav-group"><div class="nav-group-title">${escapeHtml(DOMAIN_LABELS[domain] || domain)}</div>${rows}</div>`;
      })
      .join("");
    return;
  }

  if (state.view === "handbook") {
    const core = state.handbook.filter(
      (it) => it.group === "core" && (!q || `${it.title} ${it.path}`.toLowerCase().includes(q))
    );
    const raw = state.handbook.filter(
      (it) => it.group === "raw_notes" && (!q || `${it.title} ${it.path}`.toLowerCase().includes(q))
    );
    const renderGroup = (label, items) => {
      if (!items.length) return "";
      const rows = items
        .map((it) => {
          const active = it.path === state.activeHandbookPath ? "is-active" : "";
          return `
            <button type="button" class="nav-item ${active}" data-handbook-path="${escapeHtml(it.path)}">
              <span class="nav-item-main">
                <span class="nav-item-title">${escapeHtml(it.title)}</span>
                <span class="nav-item-sub">${escapeHtml(it.path.split("/").pop())}</span>
              </span>
            </button>`;
        })
        .join("");
      return `<div class="nav-group"><div class="nav-group-title">${label}</div>${rows}</div>`;
    };
    list.innerHTML = renderGroup("核心速查卡", core) + renderGroup("原始详尽笔记", raw);
    return;
  }

  if (state.view === "whiteboard") {
    const groups = new Map();
    for (const it of state.whiteboard) {
      if (q && !`${it.name} ${it.path} ${it.domain}`.toLowerCase().includes(q)) continue;
      if (!groups.has(it.domain)) groups.set(it.domain, []);
      groups.get(it.domain).push(it);
    }
    list.innerHTML = Array.from(groups.entries())
      .map(([domain, items]) => {
        const rows = items
          .map((it) => {
            const active = it.path === state.activeWbPath ? "is-active" : "";
            const marker = it.drill_id ? `<span class="nav-status is-pass">可练</span>` : "";
            return `
              <button type="button" class="nav-item ${active}" data-wb-path="${escapeHtml(it.path)}">
                <span class="nav-item-main">
                  <span class="nav-item-title">${escapeHtml(it.name)}</span>
                </span>
                ${marker}
              </button>`;
          })
          .join("");
        return `<div class="nav-group"><div class="nav-group-title">${escapeHtml(DOMAIN_LABELS[domain] || domain)}</div>${rows}</div>`;
      })
      .join("");
    return;
  }

  if (state.view === "experiments") {
    const items = state.experiments.filter(
      (it) => !q || `${it.title} ${it.path}`.toLowerCase().includes(q)
    );
    const rows = items
      .map((it) => {
        const active = it.path === state.activeExpPath ? "is-active" : "";
        const tag = it.editable ? "" : `<span class="nav-status is-todo">只读</span>`;
        return `
          <button type="button" class="nav-item ${active}" data-exp-path="${escapeHtml(it.path)}">
            <span class="nav-item-main">
              <span class="nav-item-title">${escapeHtml(it.title)}</span>
              <span class="nav-item-sub">${escapeHtml(it.path.split("/").pop())}</span>
            </span>
            ${tag}
          </button>`;
      })
      .join("");
    list.innerHTML = `<div class="nav-group"><div class="nav-group-title">实验记录与说明</div>${rows}</div>`;
  }
}

async function switchView(viewName, { skipAutoLoad = false } = {}) {
  state.view = viewName;
  state.filter = "";
  $("sidebar-filter").value = "";

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  ["drill", "handbook", "whiteboard", "experiments"].forEach((v) => {
    const el = $(`view-${v}`);
    const active = v === viewName;
    el.classList.toggle("is-active", active);
    el.hidden = !active;
  });

  const placeholderMap = {
    drill: "筛选默写题目...",
    handbook: "筛选八股速查卡...",
    whiteboard: "搜索白板文件名...",
    experiments: "筛选实验战报...",
  };
  $("sidebar-filter").placeholder = placeholderMap[viewName] || "筛选...";
  renderSidebar();

  if (!skipAutoLoad) {
    if (viewName === "drill" && !state.activeDrillId && state.drills.length) {
      await loadDrill(state.drills[0].id);
    } else if (viewName === "handbook" && !state.activeHandbookPath && state.handbook.length) {
      await loadHandbook(state.handbook[0].path);
    } else if (viewName === "whiteboard" && !state.activeWbPath && state.whiteboard.length) {
      await loadWhiteboard(state.whiteboard[0].path);
    } else if (viewName === "experiments" && !state.activeExpPath && state.experiments.length) {
      await loadExperiment(state.experiments[0].path);
    }
  }
  if (location.hash !== `#${viewName}`) {
    history.replaceState(null, "", `#${viewName}`);
  }
}

async function loadDrill(drillId) {
  const data = await apiGet(`/api/drills/${encodeURIComponent(drillId)}`);
  state.activeDrillId = data.problem.id;
  state.drillSavedCode = data.code;
  state.drillDirty = false;
  state.drillRefCode = data.reference_code;

  $("drill-title").textContent = data.problem.title;
  $("drill-meta").textContent = `${DOMAIN_LABELS[data.problem.domain] || data.problem.domain} · ${data.problem.id}`;
  $("drill-dirty").hidden = true;

  const editor = $("drill-editor");
  editor.value = data.code;
  updateLineGutter(editor, $("drill-gutter"));

  $("drill-ref-path").textContent = data.problem.reference_path;
  renderCodeViewer($("drill-ref-viewer"), data.reference_code);

  const statusEl = $("drill-output-status");
  statusEl.className = "output-status";
  if (data.progress && data.progress.passed) {
    statusEl.textContent = `已通过 (${data.progress.pass_count || 1} 次) · 上次 ${data.progress.last_passed_at || ""}`;
    statusEl.classList.add("is-pass");
  } else {
    statusEl.textContent = "就绪 · 快捷键 ⌘/Ctrl+S 保存，⌘/Ctrl+Enter 运行单测";
  }
  $("drill-output-time").textContent = "";
  $("drill-output-body").textContent = "";
  renderSidebar();
}

async function saveDrill() {
  if (!state.activeDrillId) return;
  const code = $("drill-editor").value;
  await apiPost(`/api/drills/${encodeURIComponent(state.activeDrillId)}/save`, { code });
  state.drillSavedCode = code;
  state.drillDirty = false;
  $("drill-dirty").hidden = true;
  showToast("已保存草稿");
}

async function checkDrill() {
  if (!state.activeDrillId) return;
  const btn = $("drill-check-btn");
  const statusEl = $("drill-output-status");
  const bodyEl = $("drill-output-body");
  btn.disabled = true;
  statusEl.className = "output-status";
  statusEl.textContent = "正在运行 pytest 单测...";
  $("drill-output-time").textContent = "";

  try {
    const code = $("drill-editor").value;
    const res = await apiPost(`/api/drills/${encodeURIComponent(state.activeDrillId)}/check`, { code });
    state.drillSavedCode = code;
    state.drillDirty = false;
    $("drill-dirty").hidden = true;
    state.drillsPassed = res.drills_passed;
    updateGlobalProgress();

    const idx = state.drills.findIndex((d) => d.id === state.activeDrillId);
    if (idx >= 0) {
      state.drills[idx].progress = res.progress;
      state.drills[idx].has_workspace = true;
    }

    statusEl.textContent = res.passed ? "通过全部单测" : `未通过 (exit ${res.returncode})`;
    statusEl.classList.toggle("is-pass", res.passed);
    statusEl.classList.toggle("is-fail", !res.passed);
    $("drill-output-time").textContent = `${res.duration_ms} ms`;
    bodyEl.textContent = [res.stdout, res.stderr].filter(Boolean).join("\n").trim() || "(无输出)";
    renderSidebar();
  } catch (err) {
    statusEl.textContent = "运行出错";
    statusEl.classList.add("is-fail");
    bodyEl.textContent = String(err.message || err);
  } finally {
    btn.disabled = false;
  }
}

async function resetDrill() {
  if (!state.activeDrillId) return;
  if (!confirm(`确定将 ${state.activeDrillId} 重置为初始空白模板吗？当前草稿将被覆盖。`)) return;
  const res = await apiPost(`/api/drills/${encodeURIComponent(state.activeDrillId)}/reset`, {});
  $("drill-editor").value = res.code;
  updateLineGutter($("drill-editor"), $("drill-gutter"));
  state.drillSavedCode = res.code;
  state.drillDirty = false;
  $("drill-dirty").hidden = true;
  showToast("已重置为模板");
}

function toggleDrillRef(forceState) {
  const next = typeof forceState === "boolean" ? forceState : !state.drillRefVisible;
  state.drillRefVisible = next;
  $("drill-ref-pane").hidden = !next;
  $("drill-split").classList.toggle("is-split", next);
  $("drill-ref-btn").setAttribute("aria-pressed", String(next));
}

async function loadHandbook(relPath) {
  const data = await apiGet(`/api/handbook/file?path=${encodeURIComponent(relPath)}`);
  state.activeHandbookPath = data.path;
  $("handbook-title").textContent = data.title;
  $("handbook-path").textContent = data.path;
  $("handbook-content").innerHTML = renderMarkdown(data.content, data.path);
  $("handbook-content").parentElement.scrollTop = 0;
  renderSidebar();
}

async function loadWhiteboard(relPath) {
  const data = await apiGet(`/api/whiteboard/file?path=${encodeURIComponent(relPath)}`);
  state.activeWbPath = data.path;
  state.activeWbDrillId = data.drill_id || null;
  $("wb-title").textContent = data.path.split("/").pop();
  $("wb-path").textContent = data.path;
  $("wb-drill-btn").hidden = !data.drill_id;
  $("wb-run-btn").hidden = !data.runnable;
  $("wb-output").hidden = true;
  renderCodeViewer($("wb-viewer"), data.content);
  $("wb-viewer").scrollTop = 0;
  renderSidebar();
}

async function runWhiteboard() {
  if (!state.activeWbPath) return;
  const btn = $("wb-run-btn");
  btn.disabled = true;
  $("wb-output").hidden = false;
  $("wb-output-status").className = "output-status";
  $("wb-output-status").textContent = "正在运行脚本...";
  $("wb-output-time").textContent = "";
  $("wb-output-body").textContent = "";

  try {
    const res = await apiPost("/api/whiteboard/run", { path: state.activeWbPath });
    const ok = res.returncode === 0;
    $("wb-output-status").textContent = ok ? "运行成功" : `运行失败 (exit ${res.returncode})`;
    $("wb-output-status").classList.toggle("is-pass", ok);
    $("wb-output-status").classList.toggle("is-fail", !ok);
    $("wb-output-time").textContent = `${res.duration_ms} ms`;
    $("wb-output-body").textContent = [res.stdout, res.stderr].filter(Boolean).join("\n").trim() || "(无输出)";
  } catch (err) {
    $("wb-output-status").textContent = "请求失败";
    $("wb-output-status").classList.add("is-fail");
    $("wb-output-body").textContent = String(err.message || err);
  } finally {
    btn.disabled = false;
  }
}

function setExpMode(mode) {
  state.expMode = mode;
  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.expMode === mode);
  });
  const editing = mode === "edit" && state.expEditable;
  $("exp-preview-wrap").hidden = editing;
  $("exp-editor-wrap").hidden = !editing;
  if (!editing && state.activeExpPath) {
    $("exp-preview").innerHTML = renderMarkdown($("exp-editor").value, state.activeExpPath);
  }
}

async function loadExperiment(relPath) {
  const data = await apiGet(`/api/experiments/file?path=${encodeURIComponent(relPath)}`);
  state.activeExpPath = data.path;
  state.expSavedContent = data.content;
  state.expEditable = Boolean(data.editable);
  state.expDirty = false;
  $("exp-title").textContent = data.title;
  $("exp-path").textContent = data.path;
  $("exp-dirty").hidden = true;
  $("exp-editor").value = data.content;
  $("exp-preview").innerHTML = renderMarkdown(data.content, data.path);
  $("exp-mode-toggle").hidden = !state.expEditable;
  $("exp-save-btn").hidden = !state.expEditable;
  setExpMode("preview");
  renderSidebar();
}

async function saveExperiment() {
  if (!state.activeExpPath || !state.expEditable) return;
  const content = $("exp-editor").value;
  await apiPost("/api/experiments/save", { path: state.activeExpPath, content });
  state.expSavedContent = content;
  state.expDirty = false;
  $("exp-dirty").hidden = true;
  $("exp-preview").innerHTML = renderMarkdown(content, state.activeExpPath);
  showToast("已保存实验战报");
}

function wireCodeEditorKeys(textarea, gutter, { onSave, onRun }) {
  textarea.addEventListener("input", () => {
    updateLineGutter(textarea, gutter);
    state.drillDirty = textarea.value !== state.drillSavedCode;
    $("drill-dirty").hidden = !state.drillDirty;
  });

  textarea.addEventListener("scroll", () => {
    gutter.scrollTop = textarea.scrollTop;
  });

  textarea.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      onSave().catch((err) => showToast(`保存失败: ${err.message}`));
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      onRun();
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      const start = textarea.selectionStart;
      const end = textarea.selectionEnd;
      textarea.value = `${textarea.value.slice(0, start)}    ${textarea.value.slice(end)}`;
      textarea.selectionStart = textarea.selectionEnd = start + 4;
      textarea.dispatchEvent(new Event("input"));
      return;
    }
    if (e.key === "Enter") {
      const start = textarea.selectionStart;
      const before = textarea.value.slice(0, start);
      const lineStart = before.lastIndexOf("\n") + 1;
      const currentLine = before.slice(lineStart);
      const indent = (currentLine.match(/^\s*/) || [""])[0];
      const extra = currentLine.trimEnd().endsWith(":") ? "    " : "";
      e.preventDefault();
      const insert = `\n${indent}${extra}`;
      const end = textarea.selectionEnd;
      textarea.value = `${textarea.value.slice(0, start)}${insert}${textarea.value.slice(end)}`;
      textarea.selectionStart = textarea.selectionEnd = start + insert.length;
      textarea.dispatchEvent(new Event("input"));
    }
  });
}

function wireEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchView(btn.dataset.view);
      closeDrawer();
    });
  });

  document.querySelector("[data-view-link='drill']").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("drill");
  });

  $("drawer-toggle").addEventListener("click", toggleDrawer);
  $("drawer-backdrop").addEventListener("click", closeDrawer);

  $("sidebar-filter").addEventListener("input", (e) => {
    state.filter = e.target.value;
    renderSidebar();
  });

  $("sidebar-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (!btn) return;
    closeDrawer();
    if (btn.dataset.drillId) loadDrill(btn.dataset.drillId).catch((err) => showToast(err.message));
    else if (btn.dataset.handbookPath) loadHandbook(btn.dataset.handbookPath).catch((err) => showToast(err.message));
    else if (btn.dataset.wbPath) loadWhiteboard(btn.dataset.wbPath).catch((err) => showToast(err.message));
    else if (btn.dataset.expPath) loadExperiment(btn.dataset.expPath).catch((err) => showToast(err.message));
  });

  // Cross-view links inside rendered Markdown
  document.addEventListener("click", async (e) => {
    const drillBtn = e.target.closest("[data-jump-drill]");
    if (drillBtn) {
      await switchView("drill", { skipAutoLoad: true });
      await loadDrill(drillBtn.dataset.jumpDrill);
      return;
    }
    const repoLink = e.target.closest("[data-repo-link]");
    if (repoLink) {
      e.preventDefault();
      const target = repoLink.dataset.repoLink;
      if (target.startsWith("02_whiteboard/") && !target.endsWith("/")) {
        await switchView("whiteboard", { skipAutoLoad: true });
        await loadWhiteboard(target).catch((err) => showToast(err.message));
      } else if (target.startsWith("02_whiteboard/")) {
        await switchView("whiteboard", { skipAutoLoad: true });
        state.filter = target.replace(/^02_whiteboard\//, "").replace(/\/$/, "");
        $("sidebar-filter").value = state.filter;
        renderSidebar();
      } else if (target.startsWith("01_handbook/") && target.endsWith(".md")) {
        await switchView("handbook", { skipAutoLoad: true });
        await loadHandbook(target).catch((err) => showToast(err.message));
      } else if (target.startsWith("04_posttrain_lab/") && target.endsWith(".md")) {
        await switchView("experiments", { skipAutoLoad: true });
        await loadExperiment(target).catch((err) => showToast(err.message));
      } else {
        showToast(`仓库路径: ${target}`);
      }
    }
  });

  // Drill controls
  wireCodeEditorKeys($("drill-editor"), $("drill-gutter"), {
    onSave: saveDrill,
    onRun: checkDrill,
  });
  $("drill-save-btn").addEventListener("click", () => saveDrill().catch((err) => showToast(err.message)));
  $("drill-check-btn").addEventListener("click", () => checkDrill());
  $("drill-ref-btn").addEventListener("click", () => toggleDrillRef());
  $("drill-reset-btn").addEventListener("click", () => resetDrill().catch((err) => showToast(err.message)));
  $("drill-copy-ref-btn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(state.drillRefCode);
      showToast("已复制参考代码");
    } catch {
      showToast("复制失败，请手动选择");
    }
  });

  // Whiteboard controls
  $("wb-run-btn").addEventListener("click", () => runWhiteboard());
  $("wb-close-output").addEventListener("click", () => {
    $("wb-output").hidden = true;
  });
  $("wb-drill-btn").addEventListener("click", async () => {
    if (!state.activeWbDrillId) return;
    await switchView("drill", { skipAutoLoad: true });
    await loadDrill(state.activeWbDrillId);
  });

  // Experiment controls
  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.addEventListener("click", () => setExpMode(b.dataset.expMode));
  });
  $("exp-save-btn").addEventListener("click", () => saveExperiment().catch((err) => showToast(err.message)));
  $("exp-editor").addEventListener("input", (e) => {
    state.expDirty = e.target.value !== state.expSavedContent;
    $("exp-dirty").hidden = !state.expDirty;
  });
  $("exp-editor").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      saveExperiment().catch((err) => showToast(err.message));
    }
  });
}

async function init() {
  wireEvents();
  const [overview, drills, handbook, whiteboard, experiments] = await Promise.all([
    apiGet("/api/overview"),
    apiGet("/api/drills"),
    apiGet("/api/handbook"),
    apiGet("/api/whiteboard"),
    apiGet("/api/experiments"),
  ]);

  state.drillsPassed = overview.counts.drills_passed;
  state.drillsTotal = overview.counts.drills_total;
  state.drills = drills.items;
  state.drillIds = new Set(drills.items.map((d) => d.id));
  state.handbook = handbook.items;
  state.whiteboard = whiteboard.items;
  state.experiments = experiments.items;
  updateGlobalProgress();

  const initialHash = location.hash.replace("#", "");
  const initialView = ["drill", "handbook", "whiteboard", "experiments"].includes(initialHash)
    ? initialHash
    : "drill";
  await switchView(initialView);
}

init().catch((err) => {
  showToast(`初始化失败: ${err.message}`);
  console.error(err);
});
