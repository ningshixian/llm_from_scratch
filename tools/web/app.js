/* LLM Interview OS v2 offline frontend (marked + KaTeX vendored locally). */

const DOMAIN_LABELS = {
  "01_primitives": "基础组件",
  "02_attention_arch": "注意力与架构",
  "03_posttrain_rl": "后训练与对齐",
  "04_systems_serving": "推理与分布式",
  "05_rag_agent_eval": "RAG、Agent 与评测",
  other: "其他",
};

const state = {
  view: "whiteboard",
  filter: "",
  wbFilter: "all", // all | drill | todo
  wbMode: "read", // read | drill

  handbook: [],
  whiteboard: [],
  experiments: [],
  labFiles: [],
  drillById: new Map(),
  drillRefById: new Map(),

  activeHandbookPath: null,

  activeWbPath: null,
  activeWbKind: "python",
  activeWbRunnable: false,
  activeWbDrillId: null,
  activeWbExternalLab: false,

  activeDrillId: null,
  drillSavedCode: "",
  drillDirty: false,
  drillRefCode: "",
  drillRefVisible: false,

  activeExpPath: null,
  activeExpKind: "markdown",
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

/* Stateful Python syntax highlighter supporting multi-line triple-quoted docstrings. */
const PY_TOKEN_RE = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|is|None|True|False|try|except|finally|raise|with|assert|pass|break|continue|lambda|yield|global|nonlocal|async|await)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g;

function highlightPythonSegment(segment) {
  const out = [];
  let last = 0;
  let match;
  PY_TOKEN_RE.lastIndex = 0;
  while ((match = PY_TOKEN_RE.exec(segment)) !== null) {
    if (match.index > last) out.push(escapeHtml(segment.slice(last, match.index)));
    const tok = match[0];
    if (tok.startsWith("#")) out.push(`<span class="tok-com">${escapeHtml(tok)}</span>`);
    else if (tok.startsWith('"') || tok.startsWith("'")) out.push(`<span class="tok-str">${escapeHtml(tok)}</span>`);
    else if (/^\d/.test(tok)) out.push(`<span class="tok-num">${escapeHtml(tok)}</span>`);
    else out.push(`<span class="tok-kw">${escapeHtml(tok)}</span>`);
    last = PY_TOKEN_RE.lastIndex;
  }
  if (last < segment.length) out.push(escapeHtml(segment.slice(last)));
  return out.join("");
}

function highlightPythonLines(code) {
  const lines = String(code || "").split("\n");
  let activeTriple = null; // '"""' or "'''"
  return lines.map((line) => {
    let i = 0;
    let html = "";
    while (i < line.length) {
      if (activeTriple) {
        const end = line.indexOf(activeTriple, i);
        if (end === -1) {
          html += `<span class="tok-doc">${escapeHtml(line.slice(i))}</span>`;
          break;
        }
        html += `<span class="tok-doc">${escapeHtml(line.slice(i, end + 3))}</span>`;
        i = end + 3;
        activeTriple = null;
        continue;
      }
      // Find earliest triple quote or '#' comment on remaining slice
      const idxDq = line.indexOf('"""', i);
      const idxSq = line.indexOf("'''", i);
      const idxHash = line.indexOf("#", i);
      let nextTriple = -1;
      let tripleDelim = null;
      if (idxDq !== -1 && (idxSq === -1 || idxDq < idxSq)) {
        nextTriple = idxDq;
        tripleDelim = '"""';
      } else if (idxSq !== -1) {
        nextTriple = idxSq;
        tripleDelim = "'''";
      }
      if (nextTriple === -1 || (idxHash !== -1 && idxHash < nextTriple)) {
        html += highlightPythonSegment(line.slice(i));
        break;
      }
      if (nextTriple > i) html += highlightPythonSegment(line.slice(i, nextTriple));
      const closeIdx = line.indexOf(tripleDelim, nextTriple + 3);
      if (closeIdx === -1) {
        html += `<span class="tok-doc">${escapeHtml(line.slice(nextTriple))}</span>`;
        activeTriple = tripleDelim;
        break;
      }
      html += `<span class="tok-doc">${escapeHtml(line.slice(nextTriple, closeIdx + 3))}</span>`;
      i = closeIdx + 3;
    }
    return html || " ";
  });
}

function highlightShellLines(code) {
  const tokenRe = /(#.*$|"(?:\\.|[^"\\])*"|'[^']*')/g;
  return String(code || "").split("\n").map((line) => {
    const out = [];
    let last = 0;
    let match;
    tokenRe.lastIndex = 0;
    while ((match = tokenRe.exec(line)) !== null) {
      if (match.index > last) out.push(escapeHtml(line.slice(last, match.index)));
      const tok = match[0];
      if (tok.startsWith("#")) out.push(`<span class="tok-com">${escapeHtml(tok)}</span>`);
      else out.push(`<span class="tok-str">${escapeHtml(tok)}</span>`);
      last = tokenRe.lastIndex;
    }
    if (last < line.length) out.push(escapeHtml(line.slice(last)));
    return out.join("") || " ";
  });
}

function renderCodeViewer(container, code, { lang = "python" } = {}) {
  const highlighted = lang === "shell" ? highlightShellLines(code) : highlightPythonLines(code);
  const rows = highlighted.map(
    (html, idx) => `<div class="code-line"><span class="code-ln">${idx + 1}</span><span class="code-src">${html}</span></div>`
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
  if (!href || /^(https?:|mailto:|#)/i.test(href)) return null;
  const cleanHref = href.split("#")[0];
  const baseParts = basePath.split("/");
  baseParts.pop();
  const stack = [...baseParts];
  for (const part of cleanHref.split("/")) {
    if (!part || part === ".") continue;
    if (part === "..") stack.pop();
    else stack.push(part);
  }
  return stack.join("/");
}

function sanitizeHtml(rawHtml) {
  const tpl = document.createElement("template");
  tpl.innerHTML = rawHtml;
  const forbidden = tpl.content.querySelectorAll("script, iframe, object, embed, form, style");
  forbidden.forEach((el) => el.remove());
  tpl.content.querySelectorAll("*").forEach((el) => {
    for (const attr of Array.from(el.attributes)) {
      const name = attr.name.toLowerCase();
      if (name.startsWith("on")) {
        el.removeAttribute(attr.name);
      } else if ((name === "href" || name === "src") && /^\s*javascript:/i.test(attr.value)) {
        el.removeAttribute(attr.name);
      }
    }
  });
  return tpl.innerHTML;
}

/* Full offline Markdown + KaTeX rendering pipeline. */
function renderMarkdownInto(container, md, basePath, { tocListEl = null, tocRailEl = null } = {}) {
  const codeHolds = [];
  const mathHolds = [];

  const holdCode = (raw) => {
    const key = `@@CODEHOLD${codeHolds.length}@@`;
    codeHolds.push(raw);
    return key;
  };
  const holdMath = (expr, displayMode) => {
    const key = `@@MATHHOLD${mathHolds.length}@@`;
    mathHolds.push({ expr, displayMode });
    return key;
  };

  let text = String(md || "").replace(/\r\n/g, "\n");
  // Strip HTML comments (e.g. Yuque OCR comments)
  text = text.replace(/<!--[\s\S]*?-->/g, "");

  // 1. Protect fenced code blocks and inline code so '$' inside code is untouched.
  text = text.replace(/```[\s\S]*?```/g, (m) => holdCode(m));
  text = text.replace(/`[^`\n]+`/g, (m) => holdCode(m));

  // Strip noisy Yuque <font> wrappers and empty **** runs left by HTML-to-MD export.
  text = text.replace(/<\/?font\b[^>]*>/gi, "");
  text = text.replace(/\*{4}/g, "");

  // 2. Extract block math $$...$$ (single-line or multi-line).
  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_m, expr) => {
    const trimmed = expr.trim();
    if (!trimmed) return "";
    return `\n\n${holdMath(trimmed, true)}\n\n`;
  });

  // 3. Extract inline math $...$ (including Yuque spaced `$ v $` / `$ \rho < 1 $`).
  text = text.replace(/\$([^\$\n]+?)\$/g, (full, expr) => {
    const trimmed = expr.trim();
    if (!trimmed) return full;
    // Skip obvious bare currency patterns like "$100" when followed by prose without closing math
    if (/^\d+(?:[.,]\d+)?\s+[a-zA-Z\u4e00-\u9fa5]/.test(trimmed)) return full;
    return holdMath(trimmed, false);
  });

  // 4. Restore protected code blocks before marked parses Markdown.
  text = text.replace(/@@CODEHOLD(\d+)@@/g, (_m, idx) => codeHolds[Number(idx)] || "");

  // 5. Parse with marked (GFM tables, lists, nested lists, raw HTML tables/tags).
  const parsed = window.marked
    ? window.marked.parse(text, { gfm: true, breaks: false })
    : escapeHtml(text).replace(/\n/g, "<br>");

  // 6. Sanitize and inject KaTeX output.
  let safeHtml = sanitizeHtml(parsed);
  safeHtml = safeHtml.replace(/@@MATHHOLD(\d+)@@/g, (_m, idx) => {
    const item = mathHolds[Number(idx)];
    if (!item) return "";
    if (!window.katex) return escapeHtml(item.expr);
    try {
      const rendered = window.katex.renderToString(item.expr, {
        displayMode: item.displayMode,
        throwOnError: false,
        strict: false,
      });
      return item.displayMode ? `<div class="math-display-wrap">${rendered}</div>` : rendered;
    } catch {
      return `<code>${escapeHtml(item.expr)}</code>`;
    }
  });

  container.innerHTML = safeHtml;

  // 7. Post-process tables, code blocks, links, drill IDs, and images.
  container.querySelectorAll("table").forEach((tbl) => {
    if (tbl.parentElement && tbl.parentElement.classList.contains("table-scroll")) return;
    const wrap = document.createElement("div");
    wrap.className = "table-scroll";
    tbl.parentNode.insertBefore(wrap, tbl);
    wrap.appendChild(tbl);
  });

  container.querySelectorAll("pre > code").forEach((codeEl) => {
    const cls = codeEl.className || "";
    if (cls.includes("language-python") || cls.includes("language-py")) {
      codeEl.innerHTML = highlightPythonLines(codeEl.textContent || "").join("\n");
    }
  });

  container.querySelectorAll("code").forEach((codeEl) => {
    if (codeEl.parentElement && codeEl.parentElement.tagName === "PRE") return;
    const txt = (codeEl.textContent || "").trim();
    if (state.drillById.has(txt)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "drill-inline-link";
      btn.dataset.jumpDrill = txt;
      btn.textContent = txt;
      codeEl.replaceWith(btn);
    }
  });

  container.querySelectorAll("a").forEach((a) => {
    const href = a.getAttribute("href") || "";
    if (/^https?:\/\//i.test(href)) {
      a.target = "_blank";
      a.rel = "noreferrer";
      return;
    }
    const resolved = resolveRelativeRepoPath(basePath, href);
    if (resolved) {
      a.setAttribute("href", "#");
      a.dataset.repoLink = resolved;
    }
  });

  container.querySelectorAll("img").forEach((img) => {
    img.loading = "lazy";
    img.addEventListener("error", () => {
      const label = img.getAttribute("alt") || img.getAttribute("src") || "图片无法离线加载";
      const box = document.createElement("span");
      box.className = "img-fallback";
      box.textContent = `图：${label}（本地离线暂不可用）`;
      img.replaceWith(box);
    }, { once: true });
  });

  // 8. Build right-side TOC for Handbook long-form reading.
  if (tocListEl && tocRailEl) {
    const headings = Array.from(container.querySelectorAll("h2, h3"));
    if (headings.length >= 2) {
      tocListEl.innerHTML = "";
      headings.forEach((h, idx) => {
        const id = `sec-${idx}`;
        h.id = id;
        const link = document.createElement("button");
        link.type = "button";
        link.className = `toc-link ${h.tagName === "H3" ? "is-h3" : ""}`;
        link.textContent = (h.textContent || "").trim();
        link.addEventListener("click", () => {
          h.scrollIntoView({ behavior: "smooth", block: "start" });
        });
        tocListEl.appendChild(link);
      });
      tocRailEl.hidden = false;
    } else {
      tocListEl.innerHTML = "";
      tocRailEl.hidden = true;
    }
  }
}

function updateGlobalProgress() {
  $("global-progress").textContent = `默写通过 ${state.drillsPassed} / ${state.drillsTotal}`;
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
  $("wb-filter-bar").hidden = state.view !== "whiteboard";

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
    list.innerHTML = renderGroup("核心速查卡", core) + renderGroup("原始详尽笔记", raw) || `<div class="sidebar-empty">无匹配笔记</div>`;
    return;
  }

  if (state.view === "whiteboard") {
    const groups = new Map();
    for (const it of state.whiteboard) {
      const passed = Boolean(it.progress && it.progress.passed);
      if (state.wbFilter === "drill" && !it.drill_id) continue;
      if (state.wbFilter === "todo" && (!it.drill_id || passed)) continue;
      const hay = `${it.name} ${it.path} ${it.domain} ${it.drill_id || ""}`.toLowerCase();
      if (q && !hay.includes(q)) continue;
      if (!groups.has(it.domain)) groups.set(it.domain, []);
      groups.get(it.domain).push(it);
    }
    if (!groups.size) {
      list.innerHTML = `<div class="sidebar-empty">当前筛选无匹配文件</div>`;
      return;
    }
    list.innerHTML = Array.from(groups.entries())
      .map(([domain, items]) => {
        const rows = items
          .map((it) => {
            const active = it.path === state.activeWbPath ? "is-active" : "";
            const passed = Boolean(it.progress && it.progress.passed);
            let badge = "";
            if (it.drill_id) {
              badge = passed
                ? `<span class="nav-status is-pass">通过(${it.progress.pass_count || 1})</span>`
                : `<span class="nav-status is-drill">默写</span>`;
            }
            return `
              <button type="button" class="nav-item ${active}" data-wb-path="${escapeHtml(it.path)}">
                <span class="nav-item-main">
                  <span class="nav-item-title">${escapeHtml(it.name)}</span>
                  ${it.drill_id ? `<span class="nav-item-sub">${escapeHtml(it.drill_id)}</span>` : ""}
                </span>
                ${badge}
              </button>`;
          })
          .join("");
        return `<div class="nav-group"><div class="nav-group-title">${escapeHtml(DOMAIN_LABELS[domain] || domain)}</div>${rows}</div>`;
      })
      .join("");
    return;
  }

  if (state.view === "experiments") {
    const expItems = state.experiments.filter(
      (it) => !q || `${it.title} ${it.path}`.toLowerCase().includes(q)
    );
    const labItems = state.labFiles.filter(
      (it) => !q || `${it.title} ${it.path}`.toLowerCase().includes(q)
    );
    const expRows = expItems
      .map((it) => {
        const active = it.path === state.activeExpPath ? "is-active" : "";
        const tag = it.editable ? "" : `<span class="nav-status is-muted">只读</span>`;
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
    const labRows = labItems
      .map((it) => {
        const active = it.path === state.activeExpPath ? "is-active" : "";
        const badge = it.kind === "shell" ? "SH" : "PY";
        return `
          <button type="button" class="nav-item ${active}" data-exp-path="${escapeHtml(it.path)}">
            <span class="nav-item-main">
              <span class="nav-item-title">${escapeHtml(it.title)}</span>
            </span>
            <span class="nav-status is-muted">${badge}</span>
          </button>`;
      })
      .join("");
    const html =
      (expRows ? `<div class="nav-group"><div class="nav-group-title">实验战报与指南</div>${expRows}</div>` : "") +
      (labRows ? `<div class="nav-group"><div class="nav-group-title">后训练实验台源码</div>${labRows}</div>` : "");
    list.innerHTML = html || `<div class="sidebar-empty">无匹配文件</div>`;
  }
}

async function autoSaveDirtyDrill() {
  if (state.drillDirty && state.activeDrillId) {
    try {
      await saveDrill({ silent: true });
    } catch {
      // Keep dirty flag if save failed.
    }
  }
}

function updateWhiteboardHeaderControls() {
  const hasDrill = Boolean(state.activeWbDrillId);
  const inDrill = hasDrill && state.wbMode === "drill";

  $("wb-mode-toggle").hidden = !hasDrill;
  document.querySelectorAll("[data-wb-mode]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.wbMode === (inDrill ? "drill" : "read"));
  });

  $("wb-read-stage").hidden = inDrill;
  $("wb-drill-stage").hidden = !inDrill;

  $("wb-run-btn").hidden = inDrill || !state.activeWbRunnable;
  $("drill-check-btn").hidden = !inDrill;
  $("drill-save-btn").hidden = !inDrill;
  $("drill-ref-btn").hidden = !inDrill;
  $("drill-reset-btn").hidden = !inDrill;
  $("drill-dirty").hidden = !inDrill || !state.drillDirty;
}

async function setWbMode(mode) {
  if (mode === "drill" && !state.activeWbDrillId) return;
  if (state.wbMode === "drill" && mode !== "drill") {
    await autoSaveDirtyDrill();
  }
  state.wbMode = mode;
  if (mode === "drill" && state.activeWbDrillId && state.activeDrillId !== state.activeWbDrillId) {
    await loadDrillData(state.activeWbDrillId);
  }
  updateWhiteboardHeaderControls();
}

async function switchView(viewName, { skipAutoLoad = false } = {}) {
  if (state.view === "whiteboard" && viewName !== "whiteboard") {
    await autoSaveDirtyDrill();
  }
  state.view = viewName;
  state.filter = "";
  $("sidebar-filter").value = "";

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  ["handbook", "whiteboard", "experiments"].forEach((v) => {
    const el = $(`view-${v}`);
    const active = v === viewName;
    el.classList.toggle("is-active", active);
    el.hidden = !active;
  });

  const placeholderMap = {
    handbook: "筛选八股速查卡...",
    whiteboard: "搜索白板文件名或题号...",
    experiments: "筛选实验战报或后训练源码...",
  };
  $("sidebar-filter").placeholder = placeholderMap[viewName] || "筛选...";
  renderSidebar();

  if (!skipAutoLoad) {
    if (viewName === "handbook" && !state.activeHandbookPath && state.handbook.length) {
      await loadHandbook(state.handbook[0].path);
    } else if (viewName === "whiteboard" && !state.activeWbPath && state.whiteboard.length) {
      await openWhiteboardFile(state.whiteboard[0].path);
    } else if (viewName === "experiments" && !state.activeExpPath && state.experiments.length) {
      await loadExperiment(state.experiments[0].path);
    }
  }
  if (location.hash !== `#${viewName}`) {
    history.replaceState(null, "", `#${viewName}`);
  }
}

async function loadHandbook(relPath) {
  const data = await apiGet(`/api/handbook/file?path=${encodeURIComponent(relPath)}`);
  state.activeHandbookPath = data.path;
  $("handbook-title").textContent = data.title;
  $("handbook-path").textContent = data.path;
  renderMarkdownInto($("handbook-content"), data.content, data.path, {
    tocListEl: $("handbook-toc-list"),
    tocRailEl: $("handbook-toc"),
  });
  $("handbook-scroll").scrollTop = 0;
  renderSidebar();
}

async function loadDrillData(drillId) {
  const data = await apiGet(`/api/drills/${encodeURIComponent(drillId)}`);
  state.activeDrillId = data.problem.id;
  state.drillSavedCode = data.code;
  state.drillDirty = false;
  state.drillRefCode = data.reference_code;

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
}

async function openWhiteboardFile(relPath, { mode = null } = {}) {
  await autoSaveDirtyDrill();
  const data = await apiGet(`/api/whiteboard/file?path=${encodeURIComponent(relPath)}`);
  state.activeWbPath = data.path;
  state.activeWbKind = data.kind || (data.path.endsWith(".md") ? "markdown" : "python");
  state.activeWbRunnable = Boolean(data.runnable);
  state.activeWbDrillId = data.drill_id || null;
  state.activeWbExternalLab = Boolean(data.external_lab);

  $("wb-title").textContent = data.path.split("/").pop();
  $("wb-path").textContent = data.external_lab ? `${data.path}（只读）` : data.path;
  $("wb-output").hidden = true;

  if (state.activeWbKind === "markdown") {
    $("wb-code-wrap").hidden = true;
    $("wb-md-wrap").hidden = false;
    renderMarkdownInto($("wb-md-content"), data.content, data.path);
    $("wb-md-wrap").scrollTop = 0;
  } else {
    $("wb-md-wrap").hidden = true;
    $("wb-code-wrap").hidden = false;
    renderCodeViewer($("wb-viewer"), data.content);
    $("wb-viewer").scrollTop = 0;
  }

  if (state.activeWbDrillId) {
    const targetMode = mode || (state.wbFilter === "drill" || state.wbFilter === "todo" ? "drill" : "read");
    state.wbMode = targetMode;
    if (targetMode === "drill") {
      await loadDrillData(state.activeWbDrillId);
    } else {
      state.activeDrillId = null;
      state.drillDirty = false;
    }
  } else {
    state.wbMode = "read";
    state.activeDrillId = null;
    state.drillDirty = false;
  }

  updateWhiteboardHeaderControls();
  renderSidebar();
}

async function saveDrill({ silent = false } = {}) {
  if (!state.activeDrillId) return;
  const code = $("drill-editor").value;
  await apiPost(`/api/drills/${encodeURIComponent(state.activeDrillId)}/save`, { code });
  state.drillSavedCode = code;
  state.drillDirty = false;
  $("drill-dirty").hidden = true;
  if (!silent) showToast("已保存草稿");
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

    const item = state.whiteboard.find((w) => w.drill_id === state.activeDrillId);
    if (item) {
      item.progress = res.progress;
      item.has_workspace = true;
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

async function runWhiteboard() {
  if (!state.activeWbPath || !state.activeWbRunnable) return;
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
  document.querySelectorAll("[data-exp-mode]").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.expMode === mode);
  });
  const editing = mode === "edit" && state.expEditable;
  $("exp-preview-wrap").hidden = editing;
  $("exp-editor-wrap").hidden = !editing;
  if (!editing && state.activeExpPath) {
    renderMarkdownInto($("exp-preview"), $("exp-editor").value, state.activeExpPath);
  }
}

async function loadExperiment(relPath) {
  const data = await apiGet(`/api/experiments/file?path=${encodeURIComponent(relPath)}`);
  state.activeExpPath = data.path;
  state.activeExpKind = data.kind || "markdown";
  state.expSavedContent = data.content;
  state.expEditable = Boolean(data.editable);
  state.expDirty = false;
  $("exp-title").textContent = data.title;
  $("exp-path").textContent = state.activeExpKind === "markdown" ? data.path : `${data.path}（只读）`;
  $("exp-dirty").hidden = true;

  if (state.activeExpKind === "markdown") {
    $("exp-code-wrap").hidden = true;
    $("exp-preview-wrap").hidden = false;
    $("exp-editor").value = data.content;
    renderMarkdownInto($("exp-preview"), data.content, data.path);
    $("exp-mode-toggle").hidden = !state.expEditable;
    $("exp-save-btn").hidden = !state.expEditable;
    setExpMode("preview");
  } else {
    $("exp-preview-wrap").hidden = true;
    $("exp-editor-wrap").hidden = true;
    $("exp-mode-toggle").hidden = true;
    $("exp-save-btn").hidden = true;
    $("exp-code-wrap").hidden = false;
    renderCodeViewer($("exp-code-viewer"), data.content, { lang: state.activeExpKind });
    $("exp-code-viewer").scrollTop = 0;
  }
  renderSidebar();
}

async function runLabTests() {
  const btn = $("exp-run-tests-btn");
  const statusEl = $("exp-output-status");
  btn.disabled = true;
  $("exp-output").hidden = false;
  statusEl.className = "output-status";
  statusEl.textContent = "正在运行 04_posttrain_lab/tests/test_lab.py ...";
  $("exp-output-time").textContent = "";
  $("exp-output-body").textContent = "";

  try {
    const res = await apiPost("/api/experiments/run-tests", {});
    const ok = Boolean(res.passed);
    statusEl.textContent = ok ? "实验台单测全部通过" : `实验台单测未通过 (exit ${res.returncode})`;
    statusEl.classList.toggle("is-pass", ok);
    statusEl.classList.toggle("is-fail", !ok);
    $("exp-output-time").textContent = `${res.duration_ms} ms`;
    $("exp-output-body").textContent = [res.stdout, res.stderr].filter(Boolean).join("\n").trim() || "(无输出)";
  } catch (err) {
    statusEl.textContent = "运行出错";
    statusEl.classList.add("is-fail");
    $("exp-output-body").textContent = String(err.message || err);
  } finally {
    btn.disabled = false;
  }
}

async function saveExperiment() {
  if (!state.activeExpPath || !state.expEditable) return;
  const content = $("exp-editor").value;
  await apiPost("/api/experiments/save", { path: state.activeExpPath, content });
  state.expSavedContent = content;
  state.expDirty = false;
  $("exp-dirty").hidden = true;
  renderMarkdownInto($("exp-preview"), content, state.activeExpPath);
  showToast("已保存实验战报");
}

function wireCodeEditorKeys(textarea, gutter, { onSave, onRun }) {
  textarea.addEventListener("input", () => {
    updateLineGutter(textarea, gutter);
    state.drillDirty = textarea.value !== state.drillSavedCode;
    $("drill-dirty").hidden = state.wbMode !== "drill" || !state.drillDirty;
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

  document.querySelector("[data-view-link='whiteboard']").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("whiteboard");
  });

  $("drawer-toggle").addEventListener("click", toggleDrawer);
  $("drawer-backdrop").addEventListener("click", closeDrawer);

  $("sidebar-filter").addEventListener("input", (e) => {
    state.filter = e.target.value;
    renderSidebar();
  });

  document.querySelectorAll("[data-wb-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.wbFilter = btn.dataset.wbFilter;
      document.querySelectorAll("[data-wb-filter]").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.wbFilter === state.wbFilter);
      });
      renderSidebar();
    });
  });

  document.querySelectorAll("[data-wb-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setWbMode(btn.dataset.wbMode).catch((err) => showToast(err.message));
    });
  });

  $("sidebar-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (!btn) return;
    closeDrawer();
    if (btn.dataset.handbookPath) loadHandbook(btn.dataset.handbookPath).catch((err) => showToast(err.message));
    else if (btn.dataset.wbPath) openWhiteboardFile(btn.dataset.wbPath).catch((err) => showToast(err.message));
    else if (btn.dataset.expPath) loadExperiment(btn.dataset.expPath).catch((err) => showToast(err.message));
  });

  // Cross-view links inside rendered Markdown
  document.addEventListener("click", async (e) => {
    const drillBtn = e.target.closest("[data-jump-drill]");
    if (drillBtn) {
      const id = drillBtn.dataset.jumpDrill;
      const refPath = state.drillRefById.get(id);
      if (refPath) {
        await switchView("whiteboard", { skipAutoLoad: true });
        await openWhiteboardFile(refPath, { mode: "drill" });
      }
      return;
    }
    const repoLink = e.target.closest("[data-repo-link]");
    if (repoLink) {
      e.preventDefault();
      const target = repoLink.dataset.repoLink;
      if (target.startsWith("02_whiteboard/") && target.endsWith(".py")) {
        await switchView("whiteboard", { skipAutoLoad: true });
        await openWhiteboardFile(target, { mode: "read" }).catch((err) => showToast(err.message));
      } else if (target.startsWith("04_posttrain_lab/") && (target.endsWith(".py") || target.endsWith(".sh"))) {
        await switchView("experiments", { skipAutoLoad: true });
        await loadExperiment(target).catch((err) => showToast(err.message));
      } else if (target.startsWith("02_whiteboard/")) {
        await switchView("whiteboard", { skipAutoLoad: true });
        state.wbFilter = "all";
        document.querySelectorAll("[data-wb-filter]").forEach((b) => {
          b.classList.toggle("is-active", b.dataset.wbFilter === "all");
        });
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

  // Read & Drill controls
  $("wb-run-btn").addEventListener("click", () => runWhiteboard());
  $("wb-close-output").addEventListener("click", () => {
    $("wb-output").hidden = true;
  });

  wireCodeEditorKeys($("drill-editor"), $("drill-gutter"), {
    onSave: () => saveDrill({ silent: false }),
    onRun: checkDrill,
  });
  $("drill-save-btn").addEventListener("click", () => saveDrill({ silent: false }).catch((err) => showToast(err.message)));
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

  // Experiment controls
  $("exp-run-tests-btn").addEventListener("click", () => runLabTests());
  $("exp-close-output").addEventListener("click", () => {
    $("exp-output").hidden = true;
  });
  document.querySelectorAll("[data-exp-mode]").forEach((b) => {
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

  window.addEventListener("hashchange", () => {
    const hash = location.hash.replace("#", "");
    if (hash === "drill") {
      state.wbFilter = "drill";
      document.querySelectorAll("[data-wb-filter]").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.wbFilter === "drill");
      });
      switchView("whiteboard", { skipAutoLoad: true }).then(() => {
        const firstDrill = state.whiteboard.find((w) => w.drill_id);
        if (firstDrill) openWhiteboardFile(firstDrill.path, { mode: "drill" });
      });
    } else if (["handbook", "whiteboard", "experiments"].includes(hash) && hash !== state.view) {
      switchView(hash);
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
  state.drillById = new Map(drills.items.map((d) => [d.id, d]));
  state.drillRefById = new Map(drills.items.map((d) => [d.id, d.reference_path]));
  state.handbook = handbook.items;
  state.whiteboard = whiteboard.items;
  state.experiments = experiments.items;
  state.labFiles = experiments.lab_files || [];
  updateGlobalProgress();

  const rawHash = location.hash.replace("#", "");
  if (rawHash === "drill") {
    state.wbFilter = "drill";
    document.querySelectorAll("[data-wb-filter]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.wbFilter === "drill");
    });
    await switchView("whiteboard", { skipAutoLoad: true });
    const firstDrill = state.whiteboard.find((w) => w.drill_id);
    if (firstDrill) await openWhiteboardFile(firstDrill.path, { mode: "drill" });
    return;
  }

  const initialView = ["handbook", "whiteboard", "experiments"].includes(rawHash)
    ? rawHash
    : "whiteboard";
  await switchView(initialView);
}

init().catch((err) => {
  showToast(`初始化失败: ${err.message}`);
  console.error(err);
});
