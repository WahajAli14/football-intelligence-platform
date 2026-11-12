from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.config.rag import DEFAULT_RETRIEVAL_MODE
from app.config.source import SourceID

class SearchRequest(BaseModel):
    """
    Request model for searching and ask endpoints.

    """

    query: str = Field(
        ...,
        min_length=1,
        example="Which team uses high pressing?",
    )
    n_results: int = Field(
        default=3,
        description="Number of results to return",
        ge=1,
        le=10,
        examples=[3, 5, 10]
    )
    source_ids: list[SourceID] = Field(
        default = [SourceID.FOOTBALL_PROFILES],
        min_length=1,
        description="Source IDs to search in",
        examples=[["ucl_2025", "football_profiles"]]
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description=(
            "Explicit document IDs to restrict the search to (Phase 2C). "
            "Never inferred from the query - omit or leave empty for no "
            "filtering, the default. Not supported with retrieval_mode "
            "\"hybrid\" or \"rerank\"."
        ),
        examples=[["doc_1"]]
    )
    retrieval_mode: Literal["dense", "hybrid", "rerank"] = Field(
        default=DEFAULT_RETRIEVAL_MODE,
        description=(
            "Retrieval strategy. \"dense\" (default) is the only "
            "production-recommended mode. \"hybrid\" (dense+BM25, RRF) was "
            "evaluated and rejected (Phase 2B) - kept selectable for "
            "reference, not recommended. \"rerank\" (cross-encoder over "
            "the deduped dense+BM25 union) is experimental, not "
            "production-approved (Phase 2D) - it can select worse "
            "evidence than dense on some queries; see PROJECT_PLAN.md's "
            "\"2D closure\" section before using it. Neither \"hybrid\" "
            "nor \"rerank\" supports document_ids filtering yet."
        ),
        examples=["dense"],
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "Which team uses high pressing?",
                "n_results": 3,
                "source_ids": ["ucl_2025"],
                "document_ids": None,
                "retrieval_mode": "dense"
            }
        }