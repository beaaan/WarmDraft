"""WarmDraft interactive web workbench (FastAPI + bespoke frontend).

Serves a fast, offline, zero-API-call inspection and auditing workbench over
all 9 datasets, 4 LLM draft families (Opus, Astra, Gemini 4 Neon, Neon-Comp),
guided auto-demo, smart test pickers, side-by-side comparison, live batch
evaluation, unit brain scan, and saved multi-seed benchmark curves.

Run: uv run python app/demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import backend as bk

STATIC_DIR = _APP_DIR / "static"

app = FastAPI(title="WarmDraft Workbench")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class InspectReq(BaseModel):
    text: str
    dataset: str = "vi_sms"
    scheme: str = "official"
    stem: str | None = None
    budget: str = "0"
    repair: str = bk.REPAIR_MODES[0]
    custom_mute: str = ""
    perturb: str = bk.PERTURB_MODES[0]
    clone_mode: str = bk.CLONE_MODES[0]
    extra_arm: str = "ens3"
    true_label_idx: int | None = None


class PickReq(BaseModel):
    dataset: str = "vi_sms"
    scheme: str = "official"
    stem: str = "opus_1"
    budget: str = "0"
    repair: str = bk.REPAIR_MODES[0]
    custom_mute: str = ""
    class_filter: str = "Any class"
    mode: str = "any"  # any | win | error | borderline | step
    exclude_idx: int | None = None
    step_delta: int = 0


class CompareReq(BaseModel):
    text: str
    dataset: str = "vi_sms"
    scheme: str = "official"
    stem_a: str = "opus_1"
    arm_a: str = "written"
    budget_a: str = "0"
    repair_a: str = bk.REPAIR_MODES[0]
    clone_a: str = bk.CLONE_MODES[0]
    stem_b: str = "neon_comp_1"
    arm_b: str = "written"
    budget_b: str = "0"
    repair_b: str = bk.REPAIR_MODES[0]
    clone_b: str = bk.CLONE_MODES[0]
    perturb: str = bk.PERTURB_MODES[0]
    true_label_idx: int | None = None


class DisagreementReq(BaseModel):
    dataset: str = "vi_sms"
    scheme: str = "official"
    stem_a: str = "opus_1"
    arm_a: str = "written"
    budget_a: str = "0"
    repair_a: str = bk.REPAIR_MODES[0]
    stem_b: str = "neon_comp_1"
    arm_b: str = "written"
    budget_b: str = "0"
    repair_b: str = bk.REPAIR_MODES[0]
    exclude_idx: int | None = None


class SweepReq(BaseModel):
    text: str
    dataset: str = "vi_sms"
    scheme: str = "official"
    stem: str = "opus_1"
    repair: str = bk.REPAIR_MODES[0]
    perturb: str = bk.PERTURB_MODES[0]
    clone_mode: str = bk.CLONE_MODES[0]
    true_label_idx: int | None = None


class BatchReq(BaseModel):
    dataset: str = "vi_sms"
    scheme: str = "official"
    stem: str = "opus_1"
    budget: str = "0"
    repair: str = bk.REPAIR_MODES[0]
    sample_cap: str = "300"
    row_filter: str = "Written Wins only"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    return bk.api_metadata()


@app.get("/api/curated")
def get_curated(dataset: str = "vi_sms", scheme: str = "official") -> dict[str, Any]:
    return {"items": bk.api_curated_list(dataset, scheme)}


@app.post("/api/inspect")
def post_inspect(req: InspectReq) -> dict[str, Any]:
    return bk.api_inspect(
        req.text, req.dataset, req.scheme, req.stem, req.budget,
        req.repair, req.custom_mute, req.perturb, req.clone_mode,
        req.extra_arm, req.true_label_idx,
    )


@app.post("/api/pick")
def post_pick(req: PickReq) -> dict[str, Any]:
    labels = bk.data.SPECS[req.dataset].label_names
    if req.mode == "step":
        sp = bk.load_split(req.dataset, req.scheme)
        n = len(sp.test)
        idx = (int(req.exclude_idx or 0) + int(req.step_delta)) % n
        txt = sp.test["text"].iloc[idx]
        gt = int(sp.test["label"].iloc[idx])
        return {"idx": idx, "text": txt, "true_label_idx": gt, "true_label": labels[gt], "note": ""}

    idx, txt, gt, note = bk.pick_random_test_index(
        req.dataset, req.scheme, req.stem, req.budget, req.repair, req.custom_mute,
        class_filter=req.class_filter, mode=req.mode, exclude_idx=req.exclude_idx,
    )
    return {"idx": idx, "text": txt, "true_label_idx": gt, "true_label": labels[gt], "note": note}


@app.get("/api/guided/{step_idx}")
def get_guided(step_idx: int) -> dict[str, Any]:
    return bk.api_guided_step(step_idx)


@app.post("/api/compare")
def post_compare(req: CompareReq) -> dict[str, Any]:
    return bk.api_compare(
        req.text, req.dataset, req.scheme,
        req.stem_a, req.arm_a, req.budget_a, req.repair_a, req.clone_a,
        req.stem_b, req.arm_b, req.budget_b, req.repair_b, req.clone_b,
        req.perturb, req.true_label_idx,
    )


@app.post("/api/disagreement")
def post_disagreement(req: DisagreementReq) -> dict[str, Any]:
    labels = bk.data.SPECS[req.dataset].label_names
    idx, txt, gt, msg = bk.pick_disagreement_index(
        req.dataset, req.scheme,
        req.stem_a, req.arm_a, req.budget_a, req.repair_a,
        req.stem_b, req.arm_b, req.budget_b, req.repair_b,
        req.exclude_idx,
    )
    return {"idx": idx, "text": txt, "true_label_idx": gt, "true_label": labels[gt], "note": msg}


@app.post("/api/sweep")
def post_sweep(req: SweepReq) -> dict[str, Any]:
    return bk.api_sweep(
        req.text, req.dataset, req.scheme, req.stem, req.repair,
        req.perturb, req.clone_mode, req.true_label_idx,
    )


@app.post("/api/batch")
def post_batch(req: BatchReq) -> dict[str, Any]:
    return bk.api_batch(
        req.dataset, req.scheme, req.stem, req.budget,
        req.repair, req.sample_cap, req.row_filter,
    )


@app.get("/api/units")
def get_units(dataset: str = "vi_sms", stem: str = "opus_1", budget: str = "0", unit_id: int = 0) -> dict[str, Any]:
    return bk.api_units(dataset, stem, budget, unit_id)


@app.get("/api/search_term")
def get_search_term(dataset: str = "vi_sms", stem: str = "opus_1", budget: str = "0", query: str = "") -> dict[str, Any]:
    return {"matches": bk.api_search_term(dataset, stem, budget, query)}


@app.get("/api/benchmarks")
def get_benchmarks(dataset: str = "vi_sms", metric: str = "macro_f1", scheme: str = "official") -> dict[str, Any]:
    return bk.api_benchmarks(dataset, metric, scheme)


def main() -> None:
    host = os.environ.get("WARMDRAFT_HOST", "127.0.0.1")
    port = int(os.environ.get("WARMDRAFT_PORT", "7860"))
    print(f"WarmDraft Workbench -> http://{host}:{port}/")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
