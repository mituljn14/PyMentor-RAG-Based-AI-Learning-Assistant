"""Integration tests for Flask HTTP endpoints and video upload pipeline."""

from __future__ import annotations

import io


def test_health_and_readiness_endpoints(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    ready = client.get("/ready")
    assert ready.status_code == 200
    data = ready.get_json()
    assert data["status"] == "ready"
    assert data["checks"]["database"] == "ok"
    assert data["checks"]["embeddings_indexed"] == 2


def test_home_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"PyMentor" in resp.data


def test_ask_question_endpoint_and_history_crud(client):
    resp = client.post("/api/v1/questions", json={"question": "What is a Python list?"})
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["grounded"] is True
    assert len(payload["sources"]) >= 1

    hist_resp = client.get("/api/v1/history")
    assert hist_resp.status_code == 200
    items = hist_resp.get_json()["history"]
    assert len(items) == 1
    entry_id = items[0]["id"]

    del_resp = client.delete(f"/api/v1/history/{entry_id}")
    assert del_resp.status_code == 200

    empty_resp = client.get("/api/v1/history")
    assert empty_resp.get_json()["total"] == 0


def test_ask_question_validation_error(client):
    resp = client.post("/api/v1/questions", json={"question": ""})
    assert resp.status_code == 400
    assert resp.get_json()["error"]["code"] == "validation_error"


def test_video_upload_deduplication_and_deletion_flow(client):
    video_bytes = b"fake-mp4-binary-payload-123456"
    upload1 = client.post(
        "/api/v1/videos",
        data={
            "file": (io.BytesIO(video_bytes), "lesson3.mp4", "video/mp4"),
            "number": "3",
            "title": "Exception Handling",
        },
        content_type="multipart/form-data",
    )
    assert upload1.status_code == 202
    data1 = upload1.get_json()
    assert data1["duplicate"] is False
    video_id = data1["video"]["id"]

    # Check status is completed (pipeline_async=False in test settings)
    status_resp = client.get(f"/api/v1/videos/{video_id}")
    assert status_resp.status_code == 200
    assert status_resp.get_json()["status"] == "completed"
    assert status_resp.get_json()["chunk_count"] >= 1

    # Duplicate upload returns 200 with duplicate=True
    upload2 = client.post(
        "/api/v1/videos",
        data={"file": (io.BytesIO(video_bytes), "lesson3_copy.mp4", "video/mp4")},
        content_type="multipart/form-data",
    )
    assert upload2.status_code == 200
    assert upload2.get_json()["duplicate"] is True

    # Query newly indexed content
    q_resp = client.post("/api/v1/questions", json={"question": "How does exception handling work?"})
    assert q_resp.status_code == 200
    assert any(src["title"] == "Exception Handling" for src in q_resp.get_json()["sources"])

    # Delete video and verify 404 afterwards
    del_resp = client.delete(f"/api/v1/videos/{video_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/v1/videos/{video_id}").status_code == 404
