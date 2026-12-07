"""Build the in-browser version of the triage app (no server) for static hosting.

Exports each checkpoint to ONNX with HiResCAM heatmaps built in, checks ONNX
Runtime against PyTorch on the gallery wafers, and writes a manifest with model
info and gallery predictions computed by the same code the FastAPI app uses.

Usage:
    PYTHONPATH=src:. python scripts/build_static_site.py --out /path/to/site
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from app.server import CHECKPOINTS, STATIC, models, service
from wafermap.data import CLASSES, SIZE
from wafermap.explain import ExplainedModel
from wafermap.training import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-3


def export_model(model_id: str, path: Path, gallery: np.ndarray) -> None:
    model, metadata = load_checkpoint(CHECKPOINTS / f"{model_id}.pt", torch.device("cpu"))
    explained = ExplainedModel(model, metadata.arm.architecture).eval()
    example = torch.zeros(1, SIZE, SIZE)
    torch.onnx.export(
        explained, (example,), path, input_names=["grid"], output_names=["logits", "cams"],
        dynamo=True, external_data=False,
    )

    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    for wafer in gallery:
        grid = wafer[None].astype(np.float32)
        onnx_logits, onnx_cams = session.run(None, {"grid": grid})
        with torch.no_grad():
            torch_logits, torch_cams = explained(torch.from_numpy(grid))
        logit_gap = np.abs(onnx_logits - torch_logits.numpy()).max()
        cam_gap = np.abs(onnx_cams - torch_cams.numpy()).max()
        if logit_gap > TOLERANCE or cam_gap > TOLERANCE:
            raise SystemExit(f"{model_id}: ONNX differs from PyTorch (logits {logit_gap}, cams {cam_gap}).")
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, matches PyTorch on {len(gallery)} wafers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)

    infos = models()
    if not infos:
        raise SystemExit(f"No checkpoints in {CHECKPOINTS}.")
    samples = service.samples
    gallery = {}
    for info in infos:
        export_model(info.id, out / "models" / f"{info.id}.onnx", samples.maps)
        gallery[info.id] = [
            {"predicted": s.predicted, "confidence": s.confidence, "decision": s.decision}
            for s in service.triage_samples(info.id)
        ]

    manifest = {
        "classes": list(CLASSES),
        "size": SIZE,
        "models": [{**info.model_dump(), "onnx": f"models/{info.id}.onnx"} for info in infos],
        "samples": [
            {"id": int(i), "label": CLASSES[int(t)], "grid": m.tolist()}
            for i, m, t in zip(samples.ids, samples.maps, samples.targets)
        ],
        "gallery": gallery,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))

    page = (STATIC / "index.html").read_text()
    server_meta = '<meta name="wafer-backend" content="server">'
    if server_meta not in page:
        raise SystemExit("index.html is missing the wafer-backend meta tag.")
    (out / "index.html").write_text(page.replace(server_meta, server_meta.replace("server", "browser")))
    shutil.copy2(STATIC / "browser-backend.js", out / "browser-backend.js")
    shutil.copy2(ROOT / "deploy" / "huggingface" / "README.md", out / "README.md")

    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"Static site ready at {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
