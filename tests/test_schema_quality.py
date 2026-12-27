from pathlib import Path

from second_brain.config import Settings
from second_brain.server import create_mcp_server

READ_ONLY_TOOLS = {
    "get_project_context",
    "recall",
    "read_memory",
    "read_memories",
    "timeline",
    "traverse_graph",
    "list_memories",
    "brain_health",
    "open_brain_ui",
    "app_get_graph",
    "app_read_memory",
}
WRITE_TOOLS = {
    "remember",
    "update_memory",
    "supersede_memory",
    "merge_memories",
    "handoff_session",
    "ingest_source",
    "manage_proposals",
    "forget_memory",
    "restore_memory",
}


def test_all_tools_have_annotations_and_100pct_parameter_descriptions(tmp_path: Path):
    skills_dir = tmp_path / "skills"
    (skills_dir / "memory-workflow").mkdir(parents=True)
    (skills_dir / "memory-workflow" / "SKILL.md").write_text(
        "---\nname: memory-workflow\ndescription: Workflow\n---\n\n# Workflow\n",
        encoding="utf-8",
    )
    settings = Settings(
        vault_dir=tmp_path / "vault",
        db_path=tmp_path / "data" / "brain.db",
        skills_dir=skills_dir,
    )
    mcp, _ = create_mcp_server(settings)

    tools = mcp._tool_manager.list_tools()
    assert {t.name for t in tools} == (READ_ONLY_TOOLS | WRITE_TOOLS)

    for tool in tools:
        assert isinstance(tool.description, str) and len(tool.description.strip()) >= 40, (
            f"Tool '{tool.name}' description too short: {tool.description!r}"
        )
        assert tool.annotations is not None, f"Tool '{tool.name}' missing ToolAnnotations"
        assert tool.annotations.open_world_hint is False, (
            f"Tool '{tool.name}' should declare open_world_hint=False"
        )
        if tool.name in READ_ONLY_TOOLS:
            assert tool.annotations.read_only_hint is True, f"{tool.name} must be read_only_hint=True"
            assert tool.annotations.destructive_hint is False
        elif tool.name in WRITE_TOOLS:
            assert tool.annotations.read_only_hint is False, f"{tool.name} must be read_only_hint=False"

        props = tool.parameters.get("properties", {})
        for param_name, schema in props.items():
            desc = schema.get("description", "")
            assert isinstance(desc, str) and len(desc.strip()) >= 10, (
                f"Tool '{tool.name}' parameter '{param_name}' missing JSON Schema description: {schema}"
            )
