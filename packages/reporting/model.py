"""Finding and evidence-link models shared by the report, the API and the dashboard."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from trace_schema.ir import EvidenceClass

EvidenceType = Literal[
    "run",
    "invocation",
    "document",
    "measurement",
    "encoding",
    "annotation",
    "experiment",
    "attempt",
    "artifact",
    "report",
]


class EvidenceLink(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: EvidenceType
    id: str


class Finding(BaseModel):
    """One claim, its evidence class, its fixed caveats and what it rests on."""

    model_config = ConfigDict(extra="forbid")

    template: str
    evidence_class: EvidenceClass
    claim: str
    caveats: list[str] = []
    evidence: list[EvidenceLink] = Field(min_length=1)
    author: str | None = None  # set only for researcher notes
