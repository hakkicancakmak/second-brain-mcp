import {
  createBridge,
  type ExplorerBridge,
  type GraphNode,
  type GraphPayload,
  type InitialPayload,
  type MemoryDetail,
} from "./bridge";
import { ForceGraphCanvas } from "./graph";

const MEMORY_TYPES = ["decision", "bugfix", "pattern", "preference", "project", "note"] as const;

// Crisp monochrome Lucide-style icons (stroke-width 1.75)
const ICONS = {
  brand:
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="2.5"/><circle cx="6" cy="17" r="2.5"/><circle cx="18" cy="17" r="2.5"/><path d="M10.7 7.1 7.3 14.9"/><path d="M13.3 7.1 16.7 14.9"/><path d="M8.5 17h7"/></svg>',
  sidebar:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/></svg>',
  search:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
  filter:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>',
  refresh:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
  sun:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>',
  moon:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>',
  plus:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>',
  minus:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><line x1="5" y1="12" x2="19" y2="12"/></svg>',
  fit:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>',
  close:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
  fileText:
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/></svg>',
  link:
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>',
  chevronRight:
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>',
};

function esc(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

function formatDate(iso: string): string {
  if (!iso) return "";
  return iso.slice(0, 10);
}

function renderInlineMarkdown(raw: string): string {
  let s = esc(raw);
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(
    /\[\[([a-zA-Z0-9_-]+)\]\]/g,
    '<span class="wikilink" data-link-id="$1">[[$1]]</span>',
  );
  return s;
}

function renderSafeMarkdown(md: string): string {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const out: string[] = [];
  let inCode = false;
  let codeLines: string[] = [];
  let inList = false;

  const closeList = () => {
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
  };

  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      closeList();
      if (!inCode) {
        inCode = true;
        codeLines = [];
      } else {
        out.push(`<pre><code>${esc(codeLines.join("\n"))}</code></pre>`);
        inCode = false;
      }
      continue;
    }
    if (inCode) {
      codeLines.push(line);
      continue;
    }
    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      continue;
    }
    if (trimmed.startsWith("### ")) {
      closeList();
      out.push(`<h3>${renderInlineMarkdown(trimmed.slice(4))}</h3>`);
    } else if (trimmed.startsWith("## ")) {
      closeList();
      out.push(`<h2>${renderInlineMarkdown(trimmed.slice(3))}</h2>`);
    } else if (trimmed.startsWith("# ")) {
      closeList();
      out.push(`<h1>${renderInlineMarkdown(trimmed.slice(2))}</h1>`);
    } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${renderInlineMarkdown(trimmed.slice(2))}</li>`);
    } else {
      closeList();
      out.push(`<p>${renderInlineMarkdown(trimmed)}</p>`);
    }
  }
  closeList();
  if (inCode) {
    out.push(`<pre><code>${esc(codeLines.join("\n"))}</code></pre>`);
  }
  return out.join("");
}

async function boot(): Promise<void> {
  const root = document.getElementById("app");
  if (!root) return;

  const isNarrow = () => window.innerWidth < 960;

  root.innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div class="topbar-left">
          <button id="toggle-list" class="btn btn-ghost btn-icon${isNarrow() ? "" : " active"}" title="Toggle Memories List" aria-label="Toggle Memories List">${ICONS.sidebar}</button>
          <span class="separator-v"></span>
          <div class="brand">
            <span class="brand-icon">${ICONS.brand}</span>
            <span class="brand-name">Second Brain</span>
            <span id="stats-badge" class="badge badge-secondary">0 memories</span>
          </div>
        </div>
        <div class="search-box">
          <span class="search-icon">${ICONS.search}</span>
          <input id="search-input" class="search-input" type="text" placeholder="Search memories..." aria-label="Search memories" />
          <span id="search-kbd" class="search-kbd">/</span>
          <button id="search-clear" class="search-clear" title="Clear search" aria-label="Clear search">${ICONS.close}</button>
        </div>
        <div class="topbar-right">
          <select id="project-select" class="select" aria-label="Filter by project">
            <option value="">All projects</option>
          </select>
          <div class="filter-wrap">
            <button id="filter-btn" class="btn btn-outline" aria-haspopup="true" aria-expanded="false">
              ${ICONS.filter}
              <span>Filter</span>
              <span id="filter-badge" class="filter-badge" style="display:none"></span>
            </button>
            <div id="filter-popover" class="filter-popover hidden" role="dialog" aria-label="Filters"></div>
          </div>
          <button id="theme-btn" class="btn btn-ghost btn-icon" title="Toggle theme" aria-label="Toggle theme" style="display:none">${ICONS.sun}</button>
          <button id="refresh-btn" class="btn btn-ghost btn-icon" title="Refresh" aria-label="Refresh">${ICONS.refresh}</button>
        </div>
      </header>
      <div class="main">
        <aside id="sidebar" class="sidebar${isNarrow() ? " hidden" : ""}">
          <div id="notes-list" class="sidebar-list"></div>
        </aside>
        <div id="mobile-backdrop" class="mobile-backdrop"></div>
        <div class="canvas-wrap">
          <canvas id="graph-canvas"></canvas>
          <div id="empty-state" class="empty-state" style="display:none">
            <div>No matching memories.<br/>Save notes with <code>remember(...)</code> or adjust filters.</div>
          </div>
          <div class="graph-controls" role="group" aria-label="Graph zoom controls">
            <button id="zoom-in-btn" class="ctrl-btn" title="Zoom in" aria-label="Zoom in">${ICONS.plus}</button>
            <button id="zoom-out-btn" class="ctrl-btn" title="Zoom out" aria-label="Zoom out">${ICONS.minus}</button>
            <button id="fit-btn" class="ctrl-btn" title="Fit to view" aria-label="Fit to view">${ICONS.fit}</button>
          </div>
        </div>
        <aside id="drawer" class="drawer hidden">
          <div class="drawer-header">
            <h2 id="drawer-title" class="drawer-title"></h2>
            <button id="drawer-close" class="btn btn-ghost btn-icon" title="Close" aria-label="Close">${ICONS.close}</button>
          </div>
          <div id="drawer-body" class="drawer-body"></div>
        </aside>
      </div>
    </div>
  `;

  const toggleListBtn = document.getElementById("toggle-list") as HTMLButtonElement;
  const statsBadge = document.getElementById("stats-badge") as HTMLSpanElement;
  const searchInput = document.getElementById("search-input") as HTMLInputElement;
  const searchKbd = document.getElementById("search-kbd") as HTMLSpanElement;
  const searchClear = document.getElementById("search-clear") as HTMLButtonElement;
  const projectSelect = document.getElementById("project-select") as HTMLSelectElement;
  const filterBtn = document.getElementById("filter-btn") as HTMLButtonElement;
  const filterBadge = document.getElementById("filter-badge") as HTMLSpanElement;
  const filterPopover = document.getElementById("filter-popover") as HTMLDivElement;
  const themeBtn = document.getElementById("theme-btn") as HTMLButtonElement;
  const refreshBtn = document.getElementById("refresh-btn") as HTMLButtonElement;
  const sidebar = document.getElementById("sidebar") as HTMLElement;
  const notesListEl = document.getElementById("notes-list") as HTMLDivElement;
  const mobileBackdrop = document.getElementById("mobile-backdrop") as HTMLDivElement;
  const emptyStateEl = document.getElementById("empty-state") as HTMLDivElement;
  const zoomInBtn = document.getElementById("zoom-in-btn") as HTMLButtonElement;
  const zoomOutBtn = document.getElementById("zoom-out-btn") as HTMLButtonElement;
  const fitBtn = document.getElementById("fit-btn") as HTMLButtonElement;
  const drawer = document.getElementById("drawer") as HTMLElement;
  const drawerTitle = document.getElementById("drawer-title") as HTMLHeadingElement;
  const drawerBody = document.getElementById("drawer-body") as HTMLDivElement;
  const drawerClose = document.getElementById("drawer-close") as HTMLButtonElement;
  const canvas = document.getElementById("graph-canvas") as HTMLCanvasElement;

  let currentGraph: GraphPayload = {
    nodes: [],
    edges: [],
    projects: [],
    counts: { nodes: 0, edges: 0, by_type: {} },
  };
  let activeTypes = new Set<string>(MEMORY_TYPES);
  let selectedId: string | null = null;
  let includeInactive = false;
  let selectedProject = "";
  let searchQuery = "";
  let bridge: ExplorerBridge;

  const graphView = new ForceGraphCanvas(
    canvas,
    (id) => void selectMemory(id),
    () => closeDrawer(),
  );

  function currentTheme(): "dark" | "light" {
    const explicit = document.documentElement.dataset.theme;
    if (explicit === "light" || explicit === "dark") return explicit;
    return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }

  function syncThemeIcon(): void {
    themeBtn.innerHTML = currentTheme() === "dark" ? ICONS.sun : ICONS.moon;
  }

  function updateBackdrop(): void {
    const anyOverlayOpen =
      isNarrow() && (!sidebar.classList.contains("hidden") || !drawer.classList.contains("hidden"));
    mobileBackdrop.classList.toggle("visible", anyOverlayOpen);
  }

  function closeDrawer(): void {
    drawer.classList.add("hidden");
    selectedId = null;
    graphView.setSelected(null);
    renderSidebar(filteredNodes());
    updateBackdrop();
    graphView.resize();
  }

  function syncSearchChrome(): void {
    const hasQuery = searchInput.value.length > 0;
    searchClear.classList.toggle("visible", hasQuery);
    searchKbd.style.display = hasQuery ? "none" : "";
  }

  function updateFilterBadge(): void {
    const hiddenTypes = MEMORY_TYPES.length - activeTypes.size;
    const count = hiddenTypes + (includeInactive ? 1 : 0);
    filterBadge.style.display = count > 0 ? "inline-block" : "none";
    filterBadge.textContent = String(count);
    filterBtn.classList.toggle("active", count > 0);
  }

  function renderFilterPopover(): void {
    const counts = currentGraph.counts?.by_type ?? {};
    const rows = MEMORY_TYPES.map((t) => {
      const count = counts[t] ?? 0;
      const checked = activeTypes.has(t) ? "checked" : "";
      return `<label class="filter-row${count === 0 ? " muted" : ""}">
        <span class="filter-row-left">
          <input type="checkbox" data-filter-type="${t}" ${checked} />
          <span>${t}</span>
        </span>
        <span style="color:var(--fg-muted);font-size:11px">${count}</span>
      </label>`;
    }).join("");

    filterPopover.innerHTML = `
      <div class="popover-head">
        <span>Memory Types</span>
        <button id="reset-filters-btn" class="link-btn" type="button">Reset</button>
      </div>
      ${rows}
      <div class="filter-divider"></div>
      <label class="filter-row">
        <span class="filter-row-left">
          <input id="inactive-checkbox" type="checkbox" ${includeInactive ? "checked" : ""} />
          <span>Show inactive</span>
        </span>
      </label>
    `;

    filterPopover.querySelectorAll<HTMLInputElement>("[data-filter-type]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const t = cb.dataset.filterType!;
        if (cb.checked) {
          activeTypes.add(t);
        } else if (activeTypes.size > 1) {
          activeTypes.delete(t);
        } else {
          cb.checked = true;
          return;
        }
        updateFilterBadge();
        applyFiltersAndRender();
      });
    });

    const inactiveCb = document.getElementById("inactive-checkbox") as HTMLInputElement | null;
    inactiveCb?.addEventListener("change", () => {
      includeInactive = inactiveCb.checked;
      updateFilterBadge();
      void reloadGraph(false);
    });

    const resetBtn = document.getElementById("reset-filters-btn");
    resetBtn?.addEventListener("click", () => {
      activeTypes = new Set(MEMORY_TYPES);
      includeInactive = false;
      updateFilterBadge();
      renderFilterPopover();
      void reloadGraph(false);
    });
  }

  function filteredNodes(): GraphNode[] {
    const matched = currentGraph.matched_ids ? new Set(currentGraph.matched_ids) : null;
    return currentGraph.nodes.filter((n) => {
      if (!activeTypes.has(n.memory_type)) return false;
      if (matched && searchQuery.trim() && !matched.has(n.id)) return false;
      return true;
    });
  }

  function renderSidebar(nodes: GraphNode[]): void {
    notesListEl.innerHTML = nodes
      .map(
        (n) => `<div class="note-item${n.id === selectedId ? " selected" : ""}" data-id="${esc(n.id)}">
          <div class="note-item-title">
            <span style="color:var(--fg-muted);display:inline-flex;flex-shrink:0">${ICONS.fileText}</span>
            <span class="note-title-text">${esc(n.title)}</span>
          </div>
          <div class="note-item-meta">
            <span>${esc(n.project ?? "global")} · ${esc(n.memory_type)}</span>
            <span>${n.degree > 0 ? plural(n.degree, "link", "links") : ""}</span>
          </div>
        </div>`,
      )
      .join("");

    notesListEl.querySelectorAll<HTMLDivElement>(".note-item").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.id;
        if (id) void selectMemory(id);
      });
    });
  }

  function applyFiltersAndRender(): void {
    const visible = filteredNodes();
    const visibleIds = new Set(visible.map((n) => n.id));
    const visibleEdges = currentGraph.edges.filter(
      (e) => visibleIds.has(e.source) && visibleIds.has(e.target),
    );
    statsBadge.textContent = `${plural(visible.length, "memory", "memories")} · ${plural(visibleEdges.length, "link", "links")}`;
    emptyStateEl.style.display = visible.length === 0 ? "flex" : "none";
    renderSidebar(visible);
    graphView.setData(visible, visibleEdges, currentGraph.matched_ids);
    graphView.setSelected(selectedId);
  }

  function syncProjectOptions(projects: string[]): void {
    const current = selectedProject;
    projectSelect.innerHTML =
      '<option value="">All projects</option>' +
      projects.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join("");
    projectSelect.value = projects.includes(current) ? current : "";
  }

  function renderDrawer(detail: MemoryDetail): void {
    if (isNarrow()) {
      sidebar.classList.add("hidden");
      toggleListBtn.classList.remove("active");
    }

    drawerTitle.textContent = detail.title;
    const attachBtn = bridge.canAttachContext()
      ? `<button id="attach-btn" class="btn btn-default" style="margin-bottom:12px">Attach to Chat</button>`
      : "";

    const actionBtns = !bridge.isMcpApp
      ? detail.status === "active"
        ? `<button id="archive-btn" class="btn btn-outline" style="margin-bottom:12px;font-size:11px">Archive</button>`
        : `<button id="restore-btn" class="btn btn-outline" style="margin-bottom:12px;font-size:11px">Restore</button>`
      : "";

    const tagsHtml =
      detail.tags.length > 0
        ? `<div class="tags-row">${detail.tags.map((t) => `<span class="tag-token">#${esc(t)}</span>`).join("")}</div>`
        : "";

    const refsHtml =
      detail.source_refs && detail.source_refs.length > 0
        ? `<div class="section-label">Source Refs (${detail.source_refs.length})</div>
           <div class="tags-row">${detail.source_refs.map((s) => `<span class="tag-token">${esc(s)}</span>`).join("")}</div>`
        : "";

    const relatedHtml =
      detail.related.length > 0
        ? `<div class="section-label">Connections (${detail.related.length})</div>
           <div class="connections-group">${detail.related
             .map(
               (r) => `<button class="conn-btn" data-jump-id="${esc(r.id)}">
                 <span class="conn-icon">${ICONS.link}</span>
                 <span class="conn-title">${esc(r.title)}</span>
                 ${r.relation_type && r.relation_type !== "link" ? `<span class="badge badge-outline" style="font-size:10px;margin-right:4px">${esc(r.relation_type)}</span>` : ""}
                 <span class="conn-chevron">${ICONS.chevronRight}</span>
               </button>`,
             )
             .join("")}</div>`
        : "";

    drawerBody.innerHTML = `
      ${attachBtn}${actionBtns}
      <div class="meta-row">
        <span class="badge badge-secondary">${esc(detail.memory_type)}</span>
        <span class="badge badge-outline">${esc(detail.project ?? "global")}</span>
        <span class="badge badge-outline">${esc(detail.status)}</span>
        ${detail.allow_cloud === false ? `<span class="badge badge-outline">local-only</span>` : ""}
        ${typeof detail.access_count === "number" && detail.access_count > 0 ? `<span class="badge badge-outline">${detail.access_count} reads</span>` : ""}
        ${detail.updated_at ? `<span class="badge badge-outline">${esc(formatDate(detail.updated_at))}</span>` : ""}
      </div>
      ${tagsHtml}
      ${detail.summary ? `<div class="summary-card">${esc(detail.summary)}</div>` : ""}
      ${refsHtml}
      ${relatedHtml}
      <div class="section-label">Content</div>
      <div class="md-content">${renderSafeMarkdown(detail.body || "")}</div>
    `;

    const archiveEl = document.getElementById("archive-btn") as HTMLButtonElement | null;
    archiveEl?.addEventListener("click", async () => {
      if (bridge.archiveMemory && (await bridge.archiveMemory(detail.id))) {
        closeDrawer();
        void reloadGraph(false);
      }
    });
    const restoreEl = document.getElementById("restore-btn") as HTMLButtonElement | null;
    restoreEl?.addEventListener("click", async () => {
      if (bridge.restoreMemory && (await bridge.restoreMemory(detail.id))) {
        void reloadGraph(false);
        void selectMemory(detail.id);
      }
    });

    drawer.classList.remove("hidden");
    updateBackdrop();
    graphView.resize();

    drawerBody.querySelectorAll<HTMLElement>("[data-jump-id]").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.jumpId;
        if (id) void selectMemory(id, true);
      });
    });

    drawerBody.querySelectorAll<HTMLElement>("[data-link-id]").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.linkId;
        if (id) void selectMemory(id, true);
      });
    });

    const attachEl = document.getElementById("attach-btn") as HTMLButtonElement | null;
    attachEl?.addEventListener("click", async () => {
      const ok = await bridge.attachToContext(detail);
      if (ok && attachEl) {
        attachEl.textContent = "Attached ✓";
        setTimeout(() => {
          attachEl.textContent = "Attach to Chat";
        }, 1600);
      }
    });
  }

  async function selectMemory(memoryId: string, centerCamera = false): Promise<void> {
    selectedId = memoryId;
    graphView.setSelected(memoryId);
    if (centerCamera) graphView.focusNode(memoryId);
    renderSidebar(filteredNodes());
    try {
      const detail = await bridge.fetchMemory(memoryId);
      renderDrawer(detail);
    } catch {
      drawerTitle.textContent = memoryId;
      drawerBody.innerHTML = '<div class="summary-card">Unable to load memory details.</div>';
      drawer.classList.remove("hidden");
      updateBackdrop();
    }
  }

  async function reloadGraph(fit = false): Promise<void> {
    try {
      currentGraph = await bridge.fetchGraph({
        project: selectedProject || null,
        includeInactive,
        query: searchQuery.trim(),
      });
      syncProjectOptions(currentGraph.projects);
      updateFilterBadge();
      renderFilterPopover();
      applyFiltersAndRender();
      if (fit) {
        setTimeout(() => graphView.fitView(), 120);
      }
    } catch {
      statsBadge.textContent = "offline";
    }
  }

  function applyInitialPayload(payload: InitialPayload): void {
    if (typeof payload.project === "string") selectedProject = payload.project;
    if (typeof payload.include_inactive === "boolean") {
      includeInactive = payload.include_inactive;
    }
    if (payload.graph) {
      currentGraph = payload.graph;
      syncProjectOptions(currentGraph.projects);
      updateFilterBadge();
      renderFilterPopover();
      applyFiltersAndRender();
      setTimeout(() => graphView.fitView(), 140);
    }
    if (payload.selected_memory) {
      selectedId = payload.selected_memory.id;
      graphView.setSelected(selectedId);
      renderSidebar(filteredNodes());
      renderDrawer(payload.selected_memory);
    } else if (payload.selected_id) {
      void selectMemory(payload.selected_id);
    }
  }

  toggleListBtn.addEventListener("click", () => {
    const willOpen = sidebar.classList.contains("hidden");
    sidebar.classList.toggle("hidden", !willOpen);
    toggleListBtn.classList.toggle("active", willOpen);
    if (willOpen && isNarrow() && !drawer.classList.contains("hidden")) {
      drawer.classList.add("hidden");
    }
    updateBackdrop();
    graphView.resize();
  });

  mobileBackdrop.addEventListener("click", () => {
    sidebar.classList.add("hidden");
    toggleListBtn.classList.remove("active");
    drawer.classList.add("hidden");
    updateBackdrop();
    graphView.resize();
  });

  drawerClose.addEventListener("click", () => closeDrawer());

  filterBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const isHidden = filterPopover.classList.toggle("hidden");
    filterBtn.setAttribute("aria-expanded", String(!isHidden));
  });

  filterPopover.addEventListener("click", (ev) => ev.stopPropagation());
  document.addEventListener("click", () => {
    if (!filterPopover.classList.contains("hidden")) {
      filterPopover.classList.add("hidden");
      filterBtn.setAttribute("aria-expanded", "false");
    }
  });

  projectSelect.addEventListener("change", () => {
    selectedProject = projectSelect.value;
    void reloadGraph(true);
  });

  themeBtn.addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    syncThemeIcon();
    graphView.draw();
  });

  zoomInBtn.addEventListener("click", () => graphView.zoomBy(1.22));
  zoomOutBtn.addEventListener("click", () => graphView.zoomBy(0.82));
  fitBtn.addEventListener("click", () => graphView.fitView());
  refreshBtn.addEventListener("click", () => void reloadGraph(false));

  let searchTimer: number | undefined;
  searchInput.addEventListener("input", () => {
    searchQuery = searchInput.value;
    syncSearchChrome();
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => {
      void reloadGraph(false);
    }, 200);
  });

  searchClear.addEventListener("click", () => {
    searchInput.value = "";
    searchQuery = "";
    syncSearchChrome();
    void reloadGraph(false);
    searchInput.focus();
  });

  window.addEventListener("keydown", (ev) => {
    const activeTag = document.activeElement?.tagName;
    if (ev.key === "/" && activeTag !== "INPUT" && activeTag !== "TEXTAREA" && activeTag !== "SELECT") {
      ev.preventDefault();
      searchInput.focus();
    } else if (ev.key === "Escape") {
      if (!filterPopover.classList.contains("hidden")) {
        filterPopover.classList.add("hidden");
        filterBtn.setAttribute("aria-expanded", "false");
      } else if (document.activeElement === searchInput && searchInput.value) {
        searchInput.value = "";
        searchQuery = "";
        syncSearchChrome();
        void reloadGraph(false);
      } else if (!drawer.classList.contains("hidden")) {
        closeDrawer();
      }
    }
  });

  window.addEventListener("resize", () => {
    if (isNarrow() && !sidebar.classList.contains("hidden") && !drawer.classList.contains("hidden")) {
      sidebar.classList.add("hidden");
      toggleListBtn.classList.remove("active");
    }
    updateBackdrop();
  });

  bridge = await createBridge(applyInitialPayload);
  if (!bridge.isMcpApp) {
    themeBtn.style.display = "inline-flex";
    syncThemeIcon();
  }
  if (!bridge.isMcpApp || currentGraph.nodes.length === 0) {
    await reloadGraph(true);
  }
}

void boot();
