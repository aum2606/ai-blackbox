"""SAE compatibility gate (ADD §7.2, ADR-012). Needs `uv sync --group neural`.

Run: ``uv run python scripts/compat_sae.py``. It checks that the pinned SAE actually fits the
activations our hooks read: low reconstruction error on layer 3, clearly worse error when fed the
wrong layer, and bit-identical repeats. The thresholds below were fixed before the first run.
"""

import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from demo_rag.corpus import corpus_prompts, corpus_sha256
from feature_analysis.release import SAE_K, SAE_LATENTS, SAE_RELEASE, SAE_REVISION
from feature_analysis.sae import TopKSAE
from instrumentation.pythia import PythiaAdapter
from instrumentation.resources import peak_rss_mb

LAYER = 3
CONTROL_LAYERS = (2, 4)
MAX_FVU = 0.3
MIN_CONTROL_RATIO = 1.5  # wrong-layer FVU must be at least this multiple of the right-layer FVU
REPORT = (
    Path(__file__).resolve().parents[1] / "docs" / "compatibility" / "sae-pythia-70m-deduped-32k.md"
)


def fvu(sae: TopKSAE, x: torch.Tensor) -> float:
    """Fraction of variance unexplained over the batch ``x`` [n, d]."""
    x_hat = sae.decode(*sae.encode(x))
    return float((x - x_hat).pow(2).sum() / (x - x.mean(0)).pow(2).sum())


def main() -> int:
    results: list[tuple[str, str, str]] = []

    def record(check: str, ok: bool, detail: str) -> None:
        results.append((check, "pass" if ok else "FAIL", detail))

    adapter = PythiaAdapter()
    started = time.perf_counter()
    sae = TopKSAE.from_pretrained(LAYER)
    load_seconds = time.perf_counter() - started
    record(
        "pinned config and shapes",
        sae.k == SAE_K and sae.decoder_bias.shape == (512,),
        f"k={sae.k}, latents={SAE_LATENTS}, d_in=512",
    )

    prompts = corpus_prompts()
    layers = {LAYER, *CONTROL_LAYERS}
    first: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    rest: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    for item in prompts:
        _, outputs = adapter.layer_outputs(adapter.tokenize(item.prompt), layers)
        for layer in layers:
            first[layer].append(outputs[layer][:1])
            rest[layer].append(outputs[layer][1:])
    acts = {layer: torch.cat(rest[layer]) for layer in layers}
    n_vectors = acts[LAYER].shape[0]

    right = fvu(sae, acts[LAYER])
    record(f"layer {LAYER} FVU below {MAX_FVU}", right < MAX_FVU, f"FVU {right:.4f}")
    for layer in CONTROL_LAYERS:
        wrong = fvu(sae, acts[layer])
        record(
            f"negative control: layer {layer} input is clearly worse",
            wrong >= MIN_CONTROL_RATIO * right,
            f"FVU {wrong:.4f} ({wrong / right:.2f}x, needs >= {MIN_CONTROL_RATIO}x)",
        )

    sample = acts[LAYER][:64]
    base = sae.encode(sample)
    repeats = [sae.encode(sample) for _ in range(10)]
    record(
        "10 repeated encodings bit-identical (CPU)",
        all(torch.equal(base[0], v) and torch.equal(base[1], i) for v, i in repeats),
        "values and feature IDs",
    )

    position0 = torch.cat(first[LAYER])
    rel0 = float(
        (position0 - sae.decode(*sae.encode(position0))).pow(2).sum()
        / (position0 - sae.decoder_bias).pow(2).sum()
    )

    passed = all(status == "pass" for _, status, _ in results)
    lines = [
        "# Compatibility report: sae-pythia-70m-deduped-32k",
        "",
        f"**Result:** {'passed' if passed else 'FAILED'} · generated {datetime.now(UTC):%Y-%m-%d}"
        " by `scripts/compat_sae.py`",
        "",
        f"- SAE: `{SAE_RELEASE}` at commit `{SAE_REVISION}`, layer {LAYER}, TopK k={SAE_K}",
        f"- Software: torch {torch.__version__}, Python {platform.python_version()} on"
        f" {platform.platform()}",
        f"- Data: {len(prompts)} fixture prompts, corpus `{corpus_sha256(prompts)[:12]}`,"
        f" {n_vectors} token positions (position 0 excluded)",
        "- Position 0 (attention-sink) reported separately: relative error"
        f" {rel0:.4f} against b_dec",
        f"- SAE load: {load_seconds:.1f} s",
        f"- Peak RSS: {peak_rss_mb():.0f} MB",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
        *[f"| {c} | {s} | {d} |" for c, s, d in results],
        "",
        "Passing means the SAE rebuilds these activations reasonably well on this corpus. It does",
        "not mean its features are interpretable or that their labels are correct.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
