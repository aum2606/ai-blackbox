"""SAE encodings and candidate feature annotations (ADR-012)."""

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, text


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class EncodingRecord:
    id: str
    measurement_id: str
    sae_release: str
    sae_revision: str
    layer: int
    k: int
    features: list[tuple[int, float]]
    relative_error: float
    recon_l2_error: float
    input_l2_norm: float
    created_at: str


@dataclass(frozen=True)
class AnnotationRecord:
    id: str
    feature_id: int
    label: str
    labeling_method: str
    status: str
    evidence: list[dict[str, Any]]
    corpus_sha256: str


def record_encoding(
    conn: Connection,
    *,
    measurement_id: str,
    sae_release: str,
    sae_revision: str,
    layer: int,
    k: int,
    features: list[tuple[int, float]],
    relative_error: float,
    recon_l2_error: float,
    input_l2_norm: float,
) -> str:
    encoding_id = f"enc_{uuid.uuid4().hex}"
    conn.execute(
        text(
            "INSERT INTO sae_encodings (id, measurement_id, sae_release, sae_revision, layer, k,"
            " features_json, relative_error, recon_l2_error, input_l2_norm, created_at) VALUES"
            " (:id, :m, :release, :revision, :layer, :k, :features, :rel, :err, :norm, :now)"
        ),
        {
            "id": encoding_id,
            "m": measurement_id,
            "release": sae_release,
            "revision": sae_revision,
            "layer": layer,
            "k": k,
            "features": json.dumps(features),
            "rel": relative_error,
            "err": recon_l2_error,
            "norm": input_l2_norm,
            "now": _now(),
        },
    )
    return encoding_id


def get_encoding(conn: Connection, measurement_id: str) -> EncodingRecord | None:
    row = conn.execute(
        text(
            "SELECT * FROM sae_encodings WHERE measurement_id = :m ORDER BY created_at DESC LIMIT 1"
        ),
        {"m": measurement_id},
    ).first()
    if row is None:
        return None
    return EncodingRecord(
        id=row.id,
        measurement_id=row.measurement_id,
        sae_release=row.sae_release,
        sae_revision=row.sae_revision,
        layer=row.layer,
        k=row.k,
        features=[(int(i), float(v)) for i, v in json.loads(row.features_json)],
        relative_error=row.relative_error,
        recon_l2_error=row.recon_l2_error,
        input_l2_norm=row.input_l2_norm,
        created_at=row.created_at,
    )


def upsert_annotation(
    conn: Connection,
    *,
    sae_release: str,
    sae_revision: str,
    layer: int,
    feature_id: int,
    label: str,
    labeling_method: str,
    evidence: list[dict[str, Any]],
    corpus_sha256: str,
) -> None:
    """New labels start ``unverified``; re-running the same method on the same corpus is a no-op."""
    conn.execute(
        text(
            "INSERT INTO feature_annotations (id, sae_release, sae_revision, layer, feature_id,"
            " label, labeling_method, status, evidence_json, corpus_sha256, created_at) VALUES"
            " (:id, :release, :revision, :layer, :feature, :label, :method, 'unverified',"
            " :evidence, :corpus, :now) ON CONFLICT"
            " (sae_release, layer, feature_id, labeling_method, corpus_sha256) DO NOTHING"
        ),
        {
            "id": f"ann_{uuid.uuid4().hex}",
            "release": sae_release,
            "revision": sae_revision,
            "layer": layer,
            "feature": feature_id,
            "label": label,
            "method": labeling_method,
            "evidence": json.dumps(evidence, sort_keys=True),
            "corpus": corpus_sha256,
            "now": _now(),
        },
    )


def annotations_for(
    conn: Connection, sae_release: str, layer: int, feature_ids: list[int]
) -> dict[int, AnnotationRecord]:
    """Newest annotation per feature. Features without one are simply absent."""
    found: dict[int, AnnotationRecord] = {}
    for feature_id in feature_ids:
        row = conn.execute(
            text(
                "SELECT * FROM feature_annotations WHERE sae_release = :release AND layer = :layer"
                " AND feature_id = :feature ORDER BY created_at DESC LIMIT 1"
            ),
            {"release": sae_release, "layer": layer, "feature": feature_id},
        ).first()
        if row is not None:
            found[feature_id] = AnnotationRecord(
                id=row.id,
                feature_id=feature_id,
                label=row.label,
                labeling_method=row.labeling_method,
                status=row.status,
                evidence=json.loads(row.evidence_json),
                corpus_sha256=row.corpus_sha256,
            )
    return found
