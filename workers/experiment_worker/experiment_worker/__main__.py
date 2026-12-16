"""Background model work (needs `uv sync --group neural`).

``python -m experiment_worker``                    runs one queued capture, else one experiment
``python -m experiment_worker annotate --layer 3`` builds candidate feature labels for a layer
``python -m experiment_worker sweep --case case_0007`` queues one experiment per layer and site
"""

import argparse
import os

from demo_rag.fixtures import FixtureError
from evidence_store.engine import artifact_root, database_url, make_engine
from experiment_engine.alignment import ExperimentError
from experiment_engine.runner import PatchAdapter
from feature_analysis.release import SUPPORTED_LAYERS, FeatureAdapter
from instrumentation.plan import CaptureAdapter

from experiment_worker.annotate import PromptEncoder, annotate
from experiment_worker.experiments import run_experiment_once, sweep
from experiment_worker.worker import DEFAULT_TIMEOUT_SECONDS, run_once


def _load_patch_adapter() -> PatchAdapter:
    from instrumentation.pythia import PythiaAdapter  # imports torch

    return PythiaAdapter()


def _load_adapter() -> CaptureAdapter:
    from instrumentation.pythia import PythiaAdapter  # imports torch

    return PythiaAdapter()


def _load_sae(layer: int) -> FeatureAdapter:
    from feature_analysis.sae import TopKSAE  # imports torch

    return TopKSAE.from_pretrained(layer)


def load_prompt_encoder(layer: int) -> PromptEncoder:
    from feature_analysis.sae import TopKSAE  # imports torch
    from instrumentation.pythia import PythiaAdapter

    adapter, sae = PythiaAdapter(), TopKSAE.from_pretrained(layer)

    def encode(prompt: str) -> list[tuple[str, list[tuple[int, float]]]]:
        token_ids = adapter.tokenize(prompt)
        _, outputs = adapter.layer_outputs(token_ids, {layer})
        values, indices = sae.encode(outputs[layer])
        return [
            (
                adapter.decode([token]),
                [
                    (int(f), float(v))
                    for v, f in zip(values[i], indices[i], strict=True)
                    if float(v) > 0
                ],
            )
            for i, token in enumerate(token_ids)
        ]

    return encode


def main() -> None:
    parser = argparse.ArgumentParser(prog="experiment_worker")
    commands = parser.add_subparsers(dest="command")
    labels = commands.add_parser("annotate", help="label SAE features from the fixture prompts")
    labels.add_argument("--layer", type=int, choices=SUPPORTED_LAYERS, required=True)
    grid = commands.add_parser("sweep", help="queue one experiment per layer and patch site")
    grid.add_argument("--case", required=True)
    grid.add_argument("--sites", default="first_divergent,suffix:1", help="comma-separated")
    grid.add_argument("--question-variant", type=int, choices=[0, 1, 2], default=0)
    grid.add_argument("--repeats", type=int, choices=range(1, 21), default=5, metavar="1-20")
    args = parser.parse_args()
    engine = make_engine(database_url())

    if args.command == "sweep":
        adapter = _load_patch_adapter()
        try:
            submitted = sweep(
                engine,
                adapter.tokenize,
                case_id=args.case,
                sites=args.sites.split(","),
                question_variant=args.question_variant,
                repeats=args.repeats,
            )
        except (ExperimentError, FixtureError) as err:
            raise SystemExit(f"{err.code}: {err}") from err
        queued = sum(created for _, created in submitted)
        print(f"queued {queued} experiments, {len(submitted) - queued} already existed")
        print("run `python -m experiment_worker` once per experiment")
        return

    if args.command == "annotate":
        from demo_rag.corpus import corpus_prompts

        count = annotate(engine, corpus_prompts(), load_prompt_encoder(args.layer), args.layer)
        print(f"labelled {count} features at layer {args.layer} (status: unverified)")
        return

    timeout = int(os.environ.get("WORKER_JOB_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
    result = run_once(
        engine,
        artifact_root(),
        _load_adapter,
        timeout_seconds=timeout,
        sae_factory=_load_sae,
    )
    if result.job_id is None:  # no capture waiting: take one experiment
        result = run_experiment_once(
            engine, artifact_root(), _load_patch_adapter, timeout_seconds=timeout
        )
    print(f"job:    {result.job_id or '-'}")
    print(f"status: {result.status}" + (f" ({result.error_type})" if result.error_type else ""))


if __name__ == "__main__":
    main()
