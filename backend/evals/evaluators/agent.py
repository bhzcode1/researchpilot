"""Agent evaluators (code). Tool selection compares the set of tools called, ignoring order and
repeats: "exact" needs the same set, "superset" allows extra tools."""


def tool_selection(outputs: dict, reference_outputs: dict) -> dict:
    called, want = set(outputs["tools_called"]), set(reference_outputs["expected_tools"])
    mode = reference_outputs["match_mode"]
    if mode not in ("exact", "superset"):
        raise ValueError(f"unknown match_mode {mode!r}")
    ok = called == want if mode == "exact" else called >= want
    return {"key": "tool_selection", "score": float(ok)}
