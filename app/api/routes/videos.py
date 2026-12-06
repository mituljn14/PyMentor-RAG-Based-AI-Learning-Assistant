"""REST API routes for video upload, status inspection, retry, and deletion."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from app.api.dependencies import get_container
from app.core.exceptions import NotFoundError
from app.models.schemas import VideoListResponse, VideoResponse

videos_bp = Blueprint("videos", __name__, url_prefix="/api/v1/videos")


@videos_bp.get("")
def list_videos():
    """List uploaded videos and their pipeline processing statuses."""
    container = get_container()
    records = container.video_repo.list_videos()
    videos = [VideoResponse.model_validate(rec) for rec in records]
    payload = VideoListResponse(videos=videos, total=len(videos))
    return jsonify(payload.model_dump(mode="json")), 200


@videos_bp.post("")
def upload_video():
    """Upload a video file and enqueue it for FFmpeg -> Whisper -> BGE-M3 processing."""
    container = get_container()
    file_storage = request.files.get("file") or request.files.get("video")
    title = request.form.get("title")
    number = request.form.get("number")

    record, is_duplicate = container.pipeline_service.submit_upload(
        file_storage,
        title=title,
        number=number,
    )
    video_data = VideoResponse.model_validate(record).model_dump(mode="json")
    status_code = 200 if is_duplicate else 202
    return jsonify({"video": video_data, "duplicate": is_duplicate}), status_code


@videos_bp.get("/<video_id>")
def get_video(video_id: str):
    """Get metadata and processing status for a single video."""
    container = get_container()
    record = container.video_repo.get_video(video_id)
    if record is None:
        raise NotFoundError(f"Video '{video_id}' not found.")
    return jsonify(VideoResponse.model_validate(record).model_dump(mode="json")), 200


@videos_bp.post("/<video_id>/retry")
def retry_video(video_id: str):
    """Retry processing for a failed video upload."""
    container = get_container()
    record = container.pipeline_service.retry_video(video_id)
    return jsonify(VideoResponse.model_validate(record).model_dump(mode="json")), 202


@videos_bp.delete("/<video_id>")
def delete_video(video_id: str):
    """Delete a video, its stored artifacts, and its indexed embeddings."""
    container = get_container()
    container.pipeline_service.delete_video(video_id)
    return jsonify({"deleted": True, "video_id": video_id}), 200
