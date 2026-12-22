"""Reviewer model attribution and T3 Code session records (fork feature).

ReviewEngine delegates to these so the walkthrough footer names the models that ran.
"""

from __future__ import annotations


def reviewer_attribution(
    llm: object,
    security_llm: object | None,
    *,
    security_pass: bool,
    simplicity_llm: object | None = None,
    simplicity_pass: bool = False,
    security_only: bool = False,
) -> tuple[str, str]:
    """Return (short_primary_label, walkthrough_footer_label) for the models that reviewed."""
    from mira.llm.t3code.cross_model import format_short_model_label

    def _extract(llm_obj: object) -> str:
        ran = getattr(llm_obj, "completed_models", None)
        if isinstance(ran, list) and ran:
            # A chunked review can fall back on some chunks only: name every model.
            labels = [
                format_short_model_label(m, e if isinstance(e, str) and e.strip() else None)
                for m, e in ran
            ]
            return " + ".join(dict.fromkeys(label for label in labels if label))
        cfg = getattr(llm_obj, "config", None)
        if cfg is None:
            return ""
        model = getattr(cfg, "model", "")
        if not isinstance(model, str) or not model.strip():
            return ""
        raw_opts = getattr(cfg, "t3code_options", None)
        opts = raw_opts if isinstance(raw_opts, dict) else {}
        raw_prov = getattr(cfg, "provider", "")
        prov = raw_prov.strip().lower() if isinstance(raw_prov, str) else ""
        if prov in {"t3code", "t3-code", "t3_code"}:
            effort = (
                opts.get("reasoningEffort")
                or opts.get("effort")
                or opts.get("thought_level")
                or opts.get("variant")
                or getattr(cfg, "reasoning_effort", None)
            )
        else:
            effort = (
                opts.get("reasoningEffort")
                or opts.get("effort")
                or getattr(cfg, "reasoning_effort", None)
                or getattr(cfg, "review_reasoning_effort", None)
            )
        effort_str = effort if isinstance(effort, str) and effort.strip() else None
        return format_short_model_label(model, effort_str)

    primary = _extract(llm)
    if not primary:
        return ("", "")

    passes: list[tuple[str, str]] = []
    if not security_only:
        passes.append(("Logic", primary))
    if security_pass:
        sec = _extract(security_llm) if security_llm is not None else ""
        passes.append(("Security", sec or primary))
    if simplicity_pass:
        simp = _extract(simplicity_llm) if simplicity_llm is not None else ""
        passes.append(("Simplicity", simp or primary))

    if len(passes) == 1:
        only_name, only_model = passes[0]
        label = (
            f"Reviewed by {only_model}" if only_name == "Logic" else f"{only_name} by {only_model}"
        )
        return (primary, label)

    grouped: dict[str, list[str]] = {}
    for pass_name, model_label in passes:
        grouped.setdefault(model_label, []).append(pass_name)
    parts = [f"{' + '.join(names)} by {model_label}" for model_label, names in grouped.items()]
    return (primary, " · ".join(parts))


def collect_t3_sessions(stage_llms: list[object | None]) -> list[dict]:
    """Gather deduplicated T3 Code thread execution records across stage LLMs."""
    seen_threads: set[str] = set()
    records: list[dict] = []
    for provider_obj in stage_llms:
        if provider_obj is None:
            continue
        exec_records = getattr(provider_obj, "execution_records", None)
        if not exec_records:
            continue
        for rec in exec_records:
            key = f"{rec.thread_id}:{rec.run_id or ''}"
            if key in seen_threads:
                continue
            seen_threads.add(key)
            records.append(rec.to_dict())
    return records
