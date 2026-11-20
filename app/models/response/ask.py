"""Ask endpoint response models"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

from app.models.response.common import UsageInfo


class ClaimCitation(BaseModel):
    """
    A substantive factual claim from the answer, tied to the chunk_id(s)
    that support it (Phase 3A). citation_ids is empty for a claim that
    only states the evidence is insufficient.
    """

    text: str = Field(..., examples=["Arsenal uses a high-pressing system."])
    citation_ids: List[str] = Field(..., examples=[["arsenal_profile_chunk0"]])


class AskResponse(BaseModel):
    """Response model for /ask endpoint (full RAG)."""

    query: str = Field(..., examples=["Which team uses high pressing?"])
    answer: str = Field(..., examples=["Based on the documents, Arsenal uses high pressing..."])
    claims: List[ClaimCitation] = Field(
        default_factory=list,
        description="Phase 3A: the answer's claims, each tied to supporting chunk_id(s).",
    )
    schema_valid: Optional[bool] = Field(
        default=None,
        description="Whether the model's response matched the required structured schema. None when no generation call was made (empty retrieval).",
    )
    citation_validity: Optional[float] = Field(
        default=None,
        description="Fraction of emitted citation_ids that belong to a chunk_id actually in the retrieved context. None when no generation call was made.",
    )
    usage: UsageInfo
    cost_usd: float = Field(..., examples=[0.0000523])
    total_docs: int = Field(..., examples=[2])
    retrieved_documents: Optional[List[Dict[str, Any]]] = Field(default=None)

    class Config:
        json_schema_extra = {
            "example": {
                "query": "Which team uses high pressing?",
                "answer": "Arsenal uses a high-pressing system, winning the ball back quickly after losing possession.",
                "claims": [
                    {
                        "text": "Arsenal uses a high-pressing system, winning the ball back quickly after losing possession.",
                        "citation_ids": ["arsenal_profile_chunk0"]
                    }
                ],
                "schema_valid": True,
                "citation_validity": 1.0,
                "usage": {"input_tokens": 642, "output_tokens": 58, "total_tokens": 700},
                "cost_usd": 0.0000523,
                "total_docs": 2,
                "retrieved_documents": None
            }
        }