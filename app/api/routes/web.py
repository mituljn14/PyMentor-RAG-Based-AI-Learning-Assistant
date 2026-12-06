"""Server-rendered web UI routes for PyMentor."""

from __future__ import annotations

from flask import Blueprint, redirect, render_template, request, url_for

from app.api.dependencies import get_container
from app.core.exceptions import PyMentorError

web_bp = Blueprint("web", __name__)


@web_bp.route("/", methods=["GET", "POST"])
def home():
    """Render the main PyMentor web interface and handle fallback HTML form submissions."""
    container = get_container()
    answer = ""
    incoming_query = ""
    mode_label = ""
    error_message = ""
    sources = []

    if request.method == "POST":
        incoming_query = request.form.get("question", "").strip()
        if incoming_query:
            try:
                result = container.rag_service.answer_question(incoming_query)
                answer = result.answer
                mode_label = result.mode
                sources = [s.model_dump() for s in result.sources]
            except PyMentorError as exc:
                error_message = exc.message
        else:
            error_message = "Please enter a question before submitting."

    history_records = container.video_repo.list_history(limit=20)
    videos = container.video_repo.list_videos(limit=50)
    indexed_chunks = container.embedding_repo.count()

    return render_template(
        "index.html",
        answer=answer,
        question=incoming_query,
        mode_label=mode_label,
        error_message=error_message,
        sources=sources,
        history=history_records,
        videos=videos,
        indexed_chunks=indexed_chunks,
    )


@web_bp.post("/delete/<int:entry_id>")
def delete_entry(entry_id: int):
    """Delete a history entry from the sidebar form."""
    container = get_container()
    container.video_repo.delete_history_entry(entry_id)
    return redirect(url_for("web.home"))


@web_bp.post("/clear_history")
def clear_history():
    """Clear all history entries from the sidebar form."""
    container = get_container()
    container.video_repo.clear_history()
    return redirect(url_for("web.home"))
