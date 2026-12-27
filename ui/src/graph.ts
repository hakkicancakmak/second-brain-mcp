import type { GraphEdge, GraphNode } from "./bridge";

interface SimNode extends GraphNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
}

interface Rect {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function rectsOverlap(a: Rect, b: Rect, pad = 6): boolean {
  return !(
    a.x2 + pad < b.x1 ||
    a.x1 - pad > b.x2 ||
    a.y2 + pad < b.y1 ||
    a.y1 - pad > b.y2
  );
}

export class ForceGraphCanvas {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private nodes: SimNode[] = [];
  private nodeById = new Map<string, SimNode>();
  private edges: GraphEdge[] = [];
  private adj = new Map<string, Set<string>>();

  private matchedIds: Set<string> | null = null;
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private draggedNode: SimNode | null = null;
  private dragMoved = false;
  private isPanning = false;
  private panStartX = 0;
  private panStartY = 0;

  private camX = 0;
  private camY = 0;
  private zoom = 1;
  private alpha = 0;
  private rafId: number | null = null;
  private tickCount = 0;
  private autoFitDone = false;
  private width = 600;
  private height = 400;
  private dpr = 1;

  private onSelect: (id: string) => void;
  private onClearSelect: () => void;

  constructor(
    canvas: HTMLCanvasElement,
    onSelect: (id: string) => void,
    onClearSelect: () => void,
  ) {
    this.canvas = canvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable");
    this.ctx = ctx;
    this.onSelect = onSelect;
    this.onClearSelect = onClearSelect;

    this.resize();
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(canvas.parentElement ?? canvas);

    this.bindEvents();
  }

  public resize(): void {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    this.width = Math.max(200, Math.floor(rect.width));
    this.height = Math.max(200, Math.floor(rect.height));
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.floor(this.width * this.dpr);
    this.canvas.height = Math.floor(this.height * this.dpr);
    this.draw();
  }

  public setData(nodes: GraphNode[], edges: GraphEdge[], matchedIds?: string[]): void {
    const prevPos = new Map(this.nodes.map((n) => [n.id, { x: n.x, y: n.y }]));

    const tempAdj = new Map<string, number>();
    for (const e of edges) {
      tempAdj.set(e.source, (tempAdj.get(e.source) ?? 0) + 1);
      tempAdj.set(e.target, (tempAdj.get(e.target) ?? 0) + 1);
    }

    const connected = nodes.filter((n) => (tempAdj.get(n.id) ?? 0) > 0);
    const isolated = nodes.filter((n) => (tempAdj.get(n.id) ?? 0) === 0);
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    const posMap = new Map<string, { x: number; y: number }>();
    connected.forEach((n, idx) => {
      const old = prevPos.get(n.id);
      if (old) {
        posMap.set(n.id, old);
      } else {
        const angle = idx * goldenAngle;
        const radius = 55 + Math.sqrt(idx) * 52;
        posMap.set(n.id, { x: Math.cos(angle) * radius, y: Math.sin(angle) * radius });
      }
    });

    const outerStart = connected.length > 0 ? 185 + Math.sqrt(connected.length) * 42 : 40;
    isolated.forEach((n, idx) => {
      const old = prevPos.get(n.id);
      if (old) {
        posMap.set(n.id, old);
      } else {
        const angle = idx * goldenAngle;
        const radius = outerStart + Math.sqrt(idx + 1) * 58;
        posMap.set(n.id, { x: Math.cos(angle) * radius, y: Math.sin(angle) * radius });
      }
    });

    this.nodes = nodes.map((n) => {
      const p = posMap.get(n.id) ?? { x: 0, y: 0 };
      const baseR = n.memory_type === "project" ? 9.5 : 6.5;
      return {
        ...n,
        x: p.x,
        y: p.y,
        vx: 0,
        vy: 0,
        r: Math.min(16, baseR + Math.sqrt(n.degree) * 2.2),
      };
    });

    this.nodeById = new Map(this.nodes.map((n) => [n.id, n]));
    this.edges = edges.filter((e) => this.nodeById.has(e.source) && this.nodeById.has(e.target));
    this.adj = new Map();
    for (const e of this.edges) {
      if (!this.adj.has(e.source)) this.adj.set(e.source, new Set());
      if (!this.adj.has(e.target)) this.adj.set(e.target, new Set());
      this.adj.get(e.source)!.add(e.target);
      this.adj.get(e.target)!.add(e.source);
    }

    this.matchedIds = matchedIds && matchedIds.length > 0 ? new Set(matchedIds) : null;
    this.tickCount = 0;
    this.autoFitDone = prevPos.size > 0;
    this.alpha = prevPos.size === 0 ? 1.0 : 0.4;
    this.startLoop();
  }

  public setSelected(id: string | null): void {
    this.selectedId = id;
    this.draw();
  }

  public focusNode(id: string): void {
    const node = this.nodeById.get(id);
    if (!node) return;
    this.camX = node.x;
    this.camY = node.y;
    if (this.zoom < 0.9) this.zoom = 1.0;
    this.draw();
  }

  public zoomBy(factor: number): void {
    this.zoom = Math.max(0.22, Math.min(3.5, this.zoom * factor));
    this.draw();
  }

  public fitView(): void {
    if (this.nodes.length === 0) {
      this.camX = 0;
      this.camY = 0;
      this.zoom = 1;
      this.draw();
      return;
    }
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const n of this.nodes) {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    }
    const spanX = Math.max(120, maxX - minX + 140);
    const spanY = Math.max(120, maxY - minY + 140);
    this.zoom = Math.max(
      0.28,
      Math.min(1.5, Math.min(this.width / spanX, this.height / spanY) * 0.86),
    );
    this.camX = (minX + maxX) / 2;
    this.camY = (minY + maxY) / 2;
    this.draw();
  }

  private screenToWorld(sx: number, sy: number): { x: number; y: number } {
    return {
      x: (sx - this.width / 2) / this.zoom + this.camX,
      y: (sy - this.height / 2) / this.zoom + this.camY,
    };
  }

  private worldToScreen(wx: number, wy: number): { x: number; y: number } {
    return {
      x: (wx - this.camX) * this.zoom + this.width / 2,
      y: (wy - this.camY) * this.zoom + this.height / 2,
    };
  }

  private hitTest(sx: number, sy: number): SimNode | null {
    const { x, y } = this.screenToWorld(sx, sy);
    for (let i = this.nodes.length - 1; i >= 0; i--) {
      const n = this.nodes[i];
      const dx = x - n.x;
      const dy = y - n.y;
      const hitR = n.r + 7 / this.zoom;
      if (dx * dx + dy * dy <= hitR * hitR) return n;
    }
    return null;
  }

  private bindEvents(): void {
    this.canvas.addEventListener("mousedown", (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = ev.clientX - rect.left;
      const sy = ev.clientY - rect.top;
      const hit = this.hitTest(sx, sy);
      this.dragMoved = false;
      this.panStartX = sx;
      this.panStartY = sy;
      if (hit) {
        this.draggedNode = hit;
      } else {
        this.isPanning = true;
      }
    });

    window.addEventListener("mousemove", (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = ev.clientX - rect.left;
      const sy = ev.clientY - rect.top;

      if (this.draggedNode) {
        const dist = Math.hypot(sx - this.panStartX, sy - this.panStartY);
        if (dist > 3) this.dragMoved = true;
        const w = this.screenToWorld(sx, sy);
        this.draggedNode.x = w.x;
        this.draggedNode.y = w.y;
        this.draggedNode.vx = 0;
        this.draggedNode.vy = 0;
        this.alpha = Math.max(this.alpha, 0.22);
        this.startLoop();
        return;
      }

      if (this.isPanning) {
        const dx = (sx - this.panStartX) / this.zoom;
        const dy = (sy - this.panStartY) / this.zoom;
        if (Math.hypot(dx, dy) > 1) this.dragMoved = true;
        this.camX -= dx;
        this.camY -= dy;
        this.panStartX = sx;
        this.panStartY = sy;
        this.draw();
        return;
      }

      if (sx >= 0 && sy >= 0 && sx <= this.width && sy <= this.height) {
        const hit = this.hitTest(sx, sy);
        const nextHover = hit ? hit.id : null;
        if (nextHover !== this.hoveredId) {
          this.hoveredId = nextHover;
          this.canvas.style.cursor = nextHover ? "pointer" : "grab";
          this.draw();
        }
      }
    });

    window.addEventListener("mouseup", (ev) => {
      if (this.draggedNode) {
        if (!this.dragMoved) {
          this.onSelect(this.draggedNode.id);
        }
        this.draggedNode = null;
        return;
      }
      if (this.isPanning) {
        this.isPanning = false;
        if (!this.dragMoved) {
          const rect = this.canvas.getBoundingClientRect();
          const sx = ev.clientX - rect.left;
          const sy = ev.clientY - rect.top;
          if (sx >= 0 && sy >= 0 && sx <= this.width && sy <= this.height) {
            this.selectedId = null;
            this.onClearSelect();
            this.draw();
          }
        }
      }
    });

    this.canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        const before = this.screenToWorld(sx, sy);
        const factor = ev.deltaY < 0 ? 1.12 : 0.89;
        this.zoom = Math.max(0.22, Math.min(3.5, this.zoom * factor));
        const after = this.screenToWorld(sx, sy);
        this.camX += before.x - after.x;
        this.camY += before.y - after.y;
        this.draw();
      },
      { passive: false },
    );
  }

  private startLoop(): void {
    if (this.rafId !== null) return;
    const step = () => {
      this.tick();
      this.tickCount += 1;
      if (!this.autoFitDone && this.tickCount === 28) {
        this.autoFitDone = true;
        this.fitView();
      } else {
        this.draw();
      }
      if (this.alpha > 0.015 || this.draggedNode) {
        this.rafId = requestAnimationFrame(step);
      } else {
        if (!this.autoFitDone) {
          this.autoFitDone = true;
          this.fitView();
        }
        this.rafId = null;
      }
    };
    this.rafId = requestAnimationFrame(step);
  }

  private tick(): void {
    const nCount = this.nodes.length;
    if (nCount === 0) {
      this.alpha = 0;
      return;
    }

    const repulse = 6200;
    for (let i = 0; i < nCount; i++) {
      const a = this.nodes[i];
      for (let j = i + 1; j < nCount; j++) {
        const b = this.nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let dist2 = dx * dx + dy * dy;
        if (dist2 < 1) {
          dx = 0.7;
          dy = 0.7;
          dist2 = 1;
        }
        const dist = Math.sqrt(dist2);
        const minDist = a.r + b.r + 36;
        let force = (repulse / dist2) * this.alpha;
        if (dist < minDist) {
          force += (minDist - dist) * 0.35;
        }
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    const targetLen = 135;
    for (const e of this.edges) {
      const a = this.nodeById.get(e.source);
      const b = this.nodeById.get(e.target);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.max(1, Math.sqrt(dx * dx + dy * dy));
      const force = (dist - targetLen) * 0.05 * this.alpha;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    for (const n of this.nodes) {
      if (n === this.draggedNode) continue;
      const gravity = n.degree > 0 ? 0.018 : 0.008;
      n.vx -= n.x * gravity * this.alpha;
      n.vy -= n.y * gravity * this.alpha;
      n.vx *= 0.8;
      n.vy *= 0.8;
      n.x += n.vx;
      n.y += n.vy;
    }

    this.alpha *= 0.96;
  }

  public draw(): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.width, this.height);

    const style = getComputedStyle(document.documentElement);
    const fgColor = style.getPropertyValue("--fg").trim() || "#fafafa";
    const mutedFg = style.getPropertyValue("--fg-muted").trim() || "#a1a1aa";
    const popoverBg = style.getPropertyValue("--popover").trim() || "#09090b";
    const borderColor = style.getPropertyValue("--border").trim() || "#27272a";
    const ringColor = style.getPropertyValue("--ring").trim() || "#d4d4d8";

    const isLight =
      document.documentElement.dataset.theme === "light" ||
      (document.documentElement.dataset.theme !== "dark" &&
        window.matchMedia("(prefers-color-scheme: light)").matches);

    const restNode = isLight ? "#a1a1aa" : "#52525b";
    const connectedNode = isLight ? "#52525b" : "#a1a1aa";
    const neighborNode = isLight ? "#3f3f46" : "#d4d4d8";
    const restEdge = isLight ? "rgba(24, 24, 27, 0.65)" : "rgba(161, 161, 170, 0.34)";

    ctx.save();
    ctx.translate(this.width / 2, this.height / 2);
    ctx.scale(this.zoom, this.zoom);
    ctx.translate(-this.camX, -this.camY);

    const focusId = this.hoveredId ?? this.selectedId;
    const focusNeighbors = focusId ? this.adj.get(focusId) : null;

    // 1. Monochrome architectural edges
    for (const e of this.edges) {
      const a = this.nodeById.get(e.source);
      const b = this.nodeById.get(e.target);
      if (!a || !b) continue;

      const isFocusEdge = focusId !== null && (e.source === focusId || e.target === focusId);
      ctx.save();
      ctx.globalAlpha = focusId ? (isFocusEdge ? 0.95 : 0.16) : 1;
      ctx.strokeStyle = isFocusEdge ? fgColor : restEdge;
      ctx.lineWidth = (isFocusEdge ? 1.7 : 1.2) / this.zoom;
      if (e.kind === "supersedes") {
        ctx.setLineDash([4 / this.zoom, 4 / this.zoom]);
      }

      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();

      const angle = Math.atan2(b.y - a.y, b.x - a.x);
      const tipX = b.x - Math.cos(angle) * (b.r + 3.5);
      const tipY = b.y - Math.sin(angle) * (b.r + 3.5);
      const headLen = 5.5 / this.zoom;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(tipX - headLen * Math.cos(angle - 0.42), tipY - headLen * Math.sin(angle - 0.42));
      ctx.lineTo(tipX - headLen * Math.cos(angle + 0.42), tipY - headLen * Math.sin(angle + 0.42));
      ctx.closePath();
      ctx.fillStyle = isFocusEdge ? fgColor : restEdge;
      ctx.fill();

      // Render typed relation label on focused edges (non-generic link)
      const relLabel = e.relation_type && e.relation_type !== "link" ? e.relation_type : "";
      if (relLabel && (isFocusEdge || this.zoom >= 1.15)) {
        const midX = (a.x + b.x) / 2;
        const midY = (a.y + b.y) / 2;
        ctx.font = `500 ${9.5 / this.zoom}px system-ui, sans-serif`;
        const tw = ctx.measureText(relLabel).width;
        const padX = 4 / this.zoom;
        const padY = 2 / this.zoom;
        const lh = 11 / this.zoom;
        ctx.fillStyle = popoverBg;
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 0.9 / this.zoom;
        ctx.beginPath();
        ctx.roundRect(midX - tw / 2 - padX, midY - lh / 2 - padY, tw + padX * 2, lh + padY * 2, 3 / this.zoom);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = isFocusEdge ? fgColor : mutedFg;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(relLabel, midX, midY);
      }
      ctx.restore();
    }

    // 2. Monochrome Zinc nodes
    for (const n of this.nodes) {
      const isSelected = n.id === this.selectedId;
      const isHovered = n.id === this.hoveredId;
      const isNeighbor = focusNeighbors?.has(n.id) ?? false;
      const isMatched = this.matchedIds ? this.matchedIds.has(n.id) : true;

      let opacity = n.status === "active" ? 1.0 : 0.45;
      if (this.matchedIds && !isMatched && !isSelected) opacity *= 0.22;
      if (focusId && !isSelected && !isHovered && !isNeighbor) opacity *= 0.22;

      const fill =
        isSelected || isHovered
          ? fgColor
          : isNeighbor
            ? neighborNode
            : n.degree > 0
              ? connectedNode
              : restNode;

      ctx.save();
      ctx.globalAlpha = opacity;

      if (isSelected || isHovered || (this.matchedIds && isMatched)) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r + 4 / this.zoom, 0, Math.PI * 2);
        ctx.strokeStyle = isSelected || isHovered ? ringColor : mutedFg;
        ctx.lineWidth = 1.5 / this.zoom;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      if (n.status !== "active") {
        ctx.setLineDash([3 / this.zoom, 2 / this.zoom]);
        ctx.strokeStyle = fill;
        ctx.lineWidth = 1.4 / this.zoom;
        ctx.stroke();
      } else {
        ctx.fillStyle = fill;
        ctx.fill();
        if (n.memory_type === "project" || n.memory_type === "decision") {
          ctx.strokeStyle = popoverBg;
          ctx.lineWidth = 1.2 / this.zoom;
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    ctx.restore(); // screen space

    // 3. Collision-free shadcn Tooltip labels
    const ranked = [...this.nodes].sort((a, b) => {
      const score = (n: SimNode): number => {
        if (n.id === this.hoveredId) return 1000;
        if (n.id === this.selectedId) return 900;
        if (focusNeighbors?.has(n.id)) return 700 + n.degree;
        if (this.matchedIds?.has(n.id)) return 500 + n.degree;
        return n.degree * 10;
      };
      return score(b) - score(a);
    });

    const placed: Rect[] = [];
    for (const n of ranked) {
      const isSelected = n.id === this.selectedId;
      const isHovered = n.id === this.hoveredId;
      const isNeighbor = focusNeighbors?.has(n.id) ?? false;
      const isMatched = this.matchedIds ? this.matchedIds.has(n.id) : false;

      if (focusId && !isSelected && !isHovered && !isNeighbor) continue;
      if (!isSelected && !isHovered && !isNeighbor && !isMatched && this.zoom < 0.45 && n.degree === 0) {
        continue;
      }

      const pos = this.worldToScreen(n.x, n.y);
      const labelY = pos.y + n.r * this.zoom + 6;
      if (pos.x < -60 || pos.x > this.width + 60 || labelY < -20 || labelY > this.height + 20) {
        continue;
      }

      const shortTitle = n.title.length > 26 ? `${n.title.slice(0, 24)}…` : n.title;
      const fontSize = isSelected || isHovered ? 11.5 : 11;
      ctx.font = `${isSelected || isHovered ? "600" : "500"} ${fontSize}px system-ui, sans-serif`;
      const textW = ctx.measureText(shortTitle).width;
      const rect: Rect = {
        x1: pos.x - textW / 2 - 6,
        y1: labelY - 2,
        x2: pos.x + textW / 2 + 6,
        y2: labelY + fontSize + 5,
      };

      const mustShow = isHovered || isSelected;
      if (!mustShow && placed.some((r) => rectsOverlap(r, rect, 6))) {
        continue;
      }
      placed.push(rect);

      ctx.save();
      if (isHovered || isSelected || isNeighbor) {
        ctx.fillStyle = popoverBg;
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(rect.x1, rect.y1, rect.x2 - rect.x1, rect.y2 - rect.y1, 6);
        ctx.fill();
        ctx.stroke();
      }
      ctx.globalAlpha = isSelected || isHovered || isNeighbor || isMatched ? 1 : 0.85;
      ctx.fillStyle = isSelected || isHovered ? fgColor : mutedFg;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(shortTitle, pos.x, labelY + 1);
      ctx.restore();
    }

    ctx.restore();
  }
}
