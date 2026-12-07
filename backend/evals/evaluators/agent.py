"""Agent evaluators (code). Tool selection compares the set of tools called, ignoring order and
repeats: "exact" needs the same set, "superset" allows extra tools. Routing compares the
supervisor's route exactly; a trajectory matches when both do."""


def tool_selection(outputs: dict, reference_outputs: dict) -> dict:
    called, want = set(outputs["tools_called"]), set(reference_outputs["expected_tools"])
    mode = reference_outputs["match_mode"]
    if mode not in ("exact", "superset"):
        raise ValueError(f"unknown match_mode {mode!r}")
    ok = called == want if mode == "exact" else called >= want
    return {"key": "tool_selection", "score": float(ok)}


def routing_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    return {
        "key": "routing_accuracy",
        "score": float(outputs["route"] == reference_outputs["expected_route"]),
    }


def trajectory_match(outputs: dict, reference_outputs: dict) -> dict:
    ok = (
        tool_selection(outputs, reference_outputs)["score"]
        and routing_accuracy(outputs, reference_outputs)["score"]
    )
    return {"key": "trajectory_match", "score": float(ok)}


def cost(outputs: dict) -> dict:
    """Reports the run's model calls and tokens as feedback, so summaries average them (E5)."""
    return {
        "results": [
            {"key": "model_calls", "score": outputs["model_calls"]},
            # LangSmith caps feedback scores at 1e5; exact figures: summarize()'s performance
            {"key": "ktokens", "score": outputs["total_tokens"] / 1000},
        ]
    }
