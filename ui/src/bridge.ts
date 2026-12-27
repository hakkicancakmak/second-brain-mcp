import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

export interface GraphNode {
  id: string;
  title: string;
  memory_type: string;
  project: string | null;
  status: string;
  summary: string;
  tags: string[];
  updated_at: string;
  supersedes: string | null;
  degree: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  kind: "link" | "supersedes";
  relation_type?: string;
}

export interface GraphPayload {
  nodes: GraphNode[];
  edges: GraphEdge[];
  projects: string[];
  counts: {
    nodes: number;
    edges: number;
    by_type: Record<string, number>;
  };
  matched_ids?: string[];
}

export interface RelatedRef {
  id: string;
  title: string;
  memory_type: string;
  status: string;
  relation_type?: string;
}

export interface MemoryDetail {
  id: string;
  title: string;
  memory_type: string;
  project: string | null;
  status: string;
  allow_cloud?: boolean;
  valid_from?: string;
  valid_until?: string;
  expires_at?: string;
  access_count?: number;
  summary: string;
  tags: string[];
  keywords: string[];
  links: string[];
  relations?: Array<{ target: string; type: string }>;
  source_refs?: string[];
  supersedes: string | null;
  created_at: string;
  updated_at: string;
  body: string;
  related: RelatedRef[];
  error?: string;
}

export interface InitialPayload {
  graph?: GraphPayload;
  selected_id?: string | null;
  selected_memory?: MemoryDetail | null;
  project?: string | null;
  include_inactive?: boolean;
}

export interface ExplorerBridge {
  readonly isMcpApp: boolean;
  canAttachContext(): boolean;
  fetchGraph(opts: {
    project?: string | null;
    includeInactive?: boolean;
    query?: string;
  }): Promise<GraphPayload>;
  fetchMemory(memoryId: string): Promise<MemoryDetail>;
  attachToContext(detail: MemoryDetail): Promise<boolean>;
  archiveMemory?(memoryId: string): Promise<boolean>;
  restoreMemory?(memoryId: string): Promise<boolean>;
}

function parseToolJson<T>(result: {
  structuredContent?: unknown;
  content?: Array<{ type?: string; text?: string }>;
}): T {
  if (result.structuredContent && typeof result.structuredContent === "object") {
    return result.structuredContent as T;
  }
  const textBlock = result.content?.find((c) => c.type === "text" && typeof c.text === "string");
  if (textBlock?.text) {
    return JSON.parse(textBlock.text) as T;
  }
  throw new Error("Empty tool response");
}

export async function createBridge(
  onInitialData: (data: InitialPayload) => void,
): Promise<ExplorerBridge> {
  const isEmbedded = window.parent !== window;

  if (!isEmbedded) {
    return {
      isMcpApp: false,
      canAttachContext: () => false,
      async fetchGraph({ project, includeInactive, query }) {
        const params = new URLSearchParams();
        if (project) params.set("project", project);
        if (includeInactive) params.set("include_inactive", "1");
        if (query) params.set("query", query);
        const qs = params.toString();
        const res = await fetch(`/api/graph${qs ? `?${qs}` : ""}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as GraphPayload;
      },
      async fetchMemory(memoryId: string) {
        const res = await fetch(`/api/memory/${encodeURIComponent(memoryId)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as MemoryDetail;
      },
      async attachToContext() {
        return false;
      },
      async archiveMemory(memoryId: string) {
        const res = await fetch(`/api/memory/${encodeURIComponent(memoryId)}/archive`, { method: "POST" });
        return res.ok;
      },
      async restoreMemory(memoryId: string) {
        const res = await fetch(`/api/memory/${encodeURIComponent(memoryId)}/restore`, { method: "POST" });
        return res.ok;
      },
    };
  }

  const app = new App({ name: "Second Brain Explorer", version: "0.2.0" }, {});

  app.ontoolresult = (result) => {
    try {
      const data = parseToolJson<InitialPayload>(result);
      if (data?.graph) {
        onInitialData(data);
      }
    } catch {
      // Ignore malformed/non-JSON notifications
    }
  };

  app.onhostcontextchanged = (ctx) => {
    if (ctx.theme) applyDocumentTheme(ctx.theme);
    if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  };

  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);

  return {
    isMcpApp: true,
    canAttachContext: () => Boolean(app.getHostCapabilities()?.updateModelContext),
    async fetchGraph({ project, includeInactive, query }) {
      const res = await app.callServerTool({
        name: "app_get_graph",
        arguments: {
          project: project || null,
          include_inactive: Boolean(includeInactive),
          query: query || null,
        },
      });
      return parseToolJson<GraphPayload>(res);
    },
    async fetchMemory(memoryId: string) {
      const res = await app.callServerTool({
        name: "app_read_memory",
        arguments: { memory_id: memoryId },
      });
      const detail = parseToolJson<MemoryDetail>(res);
      if (detail.error) throw new Error(detail.error);
      return detail;
    },
    async attachToContext(detail: MemoryDetail) {
      if (!app.getHostCapabilities()?.updateModelContext) return false;
      const text = [
        `# ${detail.title} (${detail.id})`,
        `Type: ${detail.memory_type}${detail.project ? ` | Project: ${detail.project}` : ""}`,
        detail.summary ? `Summary: ${detail.summary}` : "",
        "",
        detail.body,
      ]
        .filter(Boolean)
        .join("\n");

      await app.updateModelContext({
        content: [
          {
            type: "text",
            text,
            _meta: { "com.google.antigravity/ui": { label: detail.title } },
          },
        ],
      });
      return true;
    },
  };
}
