import json
import os
from openai import AuthenticationError, NotFoundError, OpenAI, OpenAIError, RateLimitError
from dotenv import load_dotenv
from pathlib import Path
from typing import List, Dict, Any, Optional

from app.config.pricing import calculate_cost, get_model_pricing

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Phase 3A: bumped whenever _build_prompt's instructions or the response
# schema change - a before/after citation-behavior comparison across eval
# runs is only valid if both runs used the same prompt. Recorded in eval
# output, not exposed via the API (an internal/eval concern, not something
# callers need).
PROMPT_VERSION = "3a-citations-v1"

# Phase 3A structured-output schema: every substantive factual claim must
# carry at least one citation_ids entry pointing at a chunk_id that was
# actually in the retrieved context for this request - enforced by OpenAI's
# strict structured-output mode at the API level, not re-validated by hand
# here. Citation *validity* (do those IDs belong to the retrieved set) is a
# semantic check the schema can't express - see _validate_citations.
_ANSWER_SCHEMA = {
    "name": "football_answer",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The complete, human-readable answer to the user's question.",
            },
            "claims": {
                "type": "array",
                "description": (
                    "Every substantive factual claim in the answer, each "
                    "tied to the chunk_id(s) that support it. A claim "
                    "stating that the evidence is insufficient needs no "
                    "citation_ids."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "citation_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["text", "citation_ids"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["answer", "claims"],
        "additionalProperties": False,
    },
}


class LLMServiceError(Exception):
    """Raised when answer generation fails. `status_code` is the HTTP status the API layer should return."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code

class LLMService:
    """
    Service for interacting with OpenAI's language models.
    Pure Generation, no retrieval or vector search logic here.
    """

    def __init__(self, model: Optional[str] = None, temperature: float = 0.3, max_tokens: int = 700):
        """
        max_tokens default raised from Phase 1's 300 to 700 for Phase 3A:
        the structured {answer, claims} response repeats each claim's text
        separately from the top-level answer, roughly doubling token needs
        versus the old plain-text format - and a response cut off at the
        token limit truncates mid-JSON (finish_reason="length"), which is
        unparseable, unlike the old format's graceful cut-off sentence.
        Verified via live retries on two multi-claim questions that failed
        at 300 (see EVAL_FINDINGS.md's Phase 3A entry).
        Initialize the LLMService with OpenAI API key.

        Args:
        model: OpenAI model to use for generation (default: OPENAI_MODEL or "gpt-4.1-mini")
        tempertature: Controls randomness of output Lower values make output more deterministic, higher values make it more creative.)
        max_tokens: Maximum number of tokens to generate in the response.
        """
        load_dotenv(PROJECT_ROOT / ".env")  # Load environment variables from .env file
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment variables.")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.total_requests = 0
        self.request_log = []  # Store details of each request for monitoring and debugging

    def _build_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Build a context string from retrieved documents to provide to the LLM.
        
        Args: retrieved_docs: List of documents with metadata and relevance scores.
        Returns: A formatted string containing the context for the LLM

        """
        context_parts = []
        for doc in retrieved_docs:
            title = doc['metadata'].get('title', 'No Title')
            content = doc['document']
            context_parts.append(
                f"chunk_id: {doc['chunk_id']}\nTitle: {title}\nContent: {content}\n\n"
            )
        return "\n\n---\n\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build a prompt for the LLM that includes the user's query and the retrieved context.
        For anti-hallucination, we explicitly instruct the model to use the
        provided context to answer the question, and (Phase 3A) to tie every
        substantive claim to the chunk_id(s) that support it, via the
        structured response schema passed separately as response_format -
        see PROMPT_VERSION and _ANSWER_SCHEMA.

        Args:
        query: The user's original query.
        context: The context string built from retrieved documents.

        Returns:
        A formatted prompt string to send to the LLM.
        """
        prompt = f"""
        You are a football tactics expert. Answer the user's question based ONLY on the provided documents.
        {context}

        USER QUESTION: {query}

        INSTRUCTIONS:
        - Answer only using the information from the documents above
        - If the documents don't contain the answer, say so explicitly in "answer" (e.g. "I don't have enough information about that based on the provided documents.") - do not invent a citation to cover for evidence that isn't there
        - Do not add information from your own knowledge
        - Be concise and to the point
        - Break your answer into its substantive factual claims in "claims"; for each claim, put the exact chunk_id(s) shown above that support it in "citation_ids" - never a chunk_id that wasn't shown above, never a chunk_id from outside this context
        - A claim that only states the evidence is insufficient needs no citation_ids
        - A claim may cite more than one chunk_id when it draws on multiple sources
        Answer:"""
        return prompt
    
    def log_request(self, query: str, input_tokens: int, output_tokens: int, cost: float, success: bool = True):
        """
        Log details of each LLM request for monitoring and debugging.
        
        Args:
        query: The user's original query.
        input_tokens: Number of tokens in the input (prompt + context).
        output_tokens: Number of tokens in the generated answer.
        cost: Calculated cost of the request based on token usage and model pricing.
        success: Whether the request was successful or if an error occurred.
        """
        self.request_log.append({
            "query": query,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "success": success
        })

    def _validate_citations(self, claims: List[Dict[str, Any]], retrieved_docs: List[Dict[str, Any]]) -> float:
        """
        Citation *validity* (Phase 3A): of every citation_id the model
        emitted across all claims, what fraction belong to a chunk_id that
        was actually in the retrieved context for this request? The schema
        can't express this - it only knows citation_ids are strings, not
        which strings were actually offered - so it's checked here, against
        the real retrieved set, after generation.

        Returns 1.0 when no citations were emitted at all (vacuously valid -
        a claim with no citation_ids, e.g. an insufficient-evidence
        acknowledgement, emits nothing to be wrong about).
        """
        retrieved_ids = {doc["chunk_id"] for doc in retrieved_docs}
        total = 0
        valid = 0
        for claim in claims:
            for citation_id in claim.get("citation_ids", []):
                total += 1
                if citation_id in retrieved_ids:
                    valid += 1
        return (valid / total) if total else 1.0

    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Generate an answer using retrieved documents as context.

        Args:
            query: User's original question
            retrieved_docs: List of documents from retrieve_similar_documents()
        Returns:
            Generated answer as string
        """
        if not retrieved_docs:
            return "No documents provided. Cannot generate an answer."

        # Build context and prompt
        context =  self._build_context(retrieved_docs= retrieved_docs)
        prompt  = self._build_prompt(query=query, context=context)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_schema", "json_schema": _ANSWER_SCHEMA},
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions about football tactics based on provided documents."},
                    {"role": "user", "content": prompt}
                ]
            )
            usage = response.usage
            input_tokens = usage.prompt_tokens
            output_tokens = usage.completion_tokens
            total_tokens = input_tokens + output_tokens

            cost = calculate_cost(model_name=self.model, input_tokens=input_tokens, output_tokens=output_tokens)

            raw_content = response.choices[0].message.content
            finish_reason = response.choices[0].finish_reason

            # Phase 3A: strict structured-output mode means the API itself
            # enforces the schema - a parse failure here means either the
            # response was truncated by max_tokens (finish_reason="length",
            # cutting the JSON off mid-structure - see max_tokens' docstring
            # above) or something is fundamentally wrong. Either way, this is
            # not a case to paper over with a best-effort guess - surfaced as
            # a controlled LLMServiceError rather than silently accepted as
            # an answer.
            try:
                parsed = json.loads(raw_content)
                answer_text = parsed["answer"]
                claims = parsed["claims"]
                schema_valid = True
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"Structured answer parse failed (finish_reason={finish_reason}): {e}")
                raise LLMServiceError(
                    "Model response did not match the required structured "
                    "answer schema - refusing to return an unverified answer.",
                    status_code=502,
                ) from e

            citation_validity = self._validate_citations(claims, retrieved_docs)

            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost += cost
            self.total_requests += 1

            return {
                "answer": answer_text.strip(),
                "claims": claims,
                "schema_valid": schema_valid,
                "citation_validity": round(citation_validity, 4),
                "prompt_version": PROMPT_VERSION,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens
                },
                "cost_usd": cost
            }

        except AuthenticationError as e:
            print("OpenAI authentication failed. Check OPENAI_API_KEY.")
            raise LLMServiceError("OpenAI authentication failed. Check your API key.", status_code=500) from e
        except NotFoundError as e:
            print(f"OpenAI model not found or not accessible: {self.model}")
            raise LLMServiceError(
                f"The configured OpenAI model '{self.model}' is not available for this API project.",
                status_code=500,
            ) from e
        except RateLimitError as e:
            if "insufficient_quota" in str(e):
                print("OpenAI quota exceeded. Check your plan and billing details.")
                raise LLMServiceError("OpenAI quota exceeded. Check your plan and billing details.", status_code=503) from e

            print("OpenAI rate limit exceeded. Try again later.")
            raise LLMServiceError("OpenAI rate limit exceeded. Try again later.", status_code=503) from e
        except OpenAIError as e:
            print(f"OpenAI API error during LLM generation: {e}")
            raise LLMServiceError("An OpenAI API error occurred while generating the answer.", status_code=502) from e
        except LLMServiceError:
            raise
        except Exception as e:
            print(f"Unexpected error during LLM generation: {e}")
            raise LLMServiceError("An unexpected error occurred while generating the answer.", status_code=500) from e

    def get_stats(self) -> Dict[str, Any]:
        """Get current usage statistics."""
        return {
            "total_requests": self.total_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_usd": round(self.total_cost, 8),
            "average_cost_per_request": round(self.total_cost / max(self.total_requests, 1), 8),
            "model": self.model
        }

    def reset_stats(self):
        """Reset all statistics."""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.total_requests = 0
        self.request_log = []


_llm_service_instance = None

def get_llm_service() -> LLMService:
    """Get or create singleton LLM service instance."""
    global _llm_service_instance
    if _llm_service_instance is None:
        _llm_service_instance = LLMService()
    return _llm_service_instance

if __name__ == "__main__":
    llmservice= get_llm_service()
        
