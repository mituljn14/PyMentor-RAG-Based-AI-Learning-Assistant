"""REST API routes for RAG question answering and chat history."""

from __future__ import annotations

from flask import Blueprint, jsonify, request
from pydantic import ValidationError as PydanticValidationError

from app.api.dependencies import get_container
from app.core.exceptions import NotFoundError, ValidationError
from app.models.schemas import HistoryEntryResponse, QuestionRequest

questions_bp = Blueprint("questions", __name__, url_prefix="/api/v1")


@questions_bp.post("/questions")
def ask_question():
    """Run semantic retrieval and Ollama LLM answer generation for a user question."""
    container = get_container()
    raw_body = request.get_json(silent=True)
    if not isinstance(raw_body, dict):
        raise ValidationError("Request body must be a JSON object.")

    try:
        req = QuestionRequest.model_validate(raw_body)
    except PydanticValidationError as exc:
        raise ValidationError("Invalid question payload.", details={"errors": exc.errors()}) from exc

    result = container.rag_service.answer_question(
        req.question,
        top_k=req.top_k,
        similarity_threshold=req.similarity_threshold,
        mode=req.mode,
        persist_history=req.persist_history,
    )
    return jsonify(result.model_dump(mode="json")), 200


@questions_bp.get("/history")
def list_history():
    """Return recent Q&A history entries."""
    container = get_container()
    limit = request.args.get("limit", default=20, type=int)
    limit = max(1, min(100, limit))
    entries = container.video_repo.list_history(limit=limit)
    items = [HistoryEntryResponse.model_validate(item).model_dump(mode="json") for item in entries]
    return jsonify({"history": items, "total": len(items)}), 200


@questions_bp.delete("/history/<int:entry_id>")
def delete_history_item(entry_id: int):
    """Delete a single chat history entry."""
    container = get_container()
    deleted = container.video_repo.delete_history_entry(entry_id)
    if not deleted:
        raise NotFoundError(f"History entry {entry_id} not found.")
    return jsonify({"deleted": True, "id": entry_id}), 200


@questions_bp.delete("/history")
def clear_all_history():
    """Clear all chat history entries."""
    container = get_container()
    removed = container.video_repo.clear_history()
    return jsonify({"cleared": True, "removed": removed}), 200
