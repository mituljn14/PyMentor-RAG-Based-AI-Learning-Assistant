import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, test } from 'node:test';
import { createExpressApp } from '../src/app.js';
import { HybridRepository } from '../src/repositories/hybridRepository.js';

let server;
let baseUrl;
let tempDir;
let repository;
let lastAskPayload = null;

const fakeAiClient = {
  async checkReady() {
    return { status: 'ready', checks: { embeddings_indexed: 16154 } };
  },
  async askQuestion(payload) {
    lastAskPayload = payload;
    return {
      question: payload.question,
      answer: 'A Python list is a mutable ordered sequence (Video #1, 0.0s - 15.0s).',
      mode: 'Concise',
      grounded: true,
      latency_ms: 12.5,
      sources: [
        {
          chunk_id: 0,
          video_id: 'v1',
          number: '1',
          title: 'Python Lists',
          start: 0.0,
          end: 15.0,
          text: 'Lists are ordered mutable sequences.',
          similarity_score: 0.91,
        },
      ],
    };
  },
  async listVideos() {
    return {
      videos: [
        {
          id: 'vid-1',
          number: '1',
          title: 'Intro',
          original_filename: 'intro.mp4',
          file_size_bytes: 1024,
          duration_seconds: 60,
          status: 'completed',
          progress: 100,
          status_message: 'Ready',
          chunk_count: 2,
        },
      ],
      total: 1,
    };
  },
  async getVideo(id) {
    return {
      id,
      number: '1',
      title: 'Intro',
      original_filename: 'intro.mp4',
      file_size_bytes: 1024,
      status: 'completed',
      progress: 100,
      status_message: 'Ready',
      chunk_count: 2,
    };
  },
  async uploadVideo({ originalName, title, number }) {
    return {
      duplicate: false,
      video: {
        id: 'vid-2',
        number: number || '2',
        title: title || originalName,
        original_filename: originalName,
        file_size_bytes: 512,
        status: 'pending',
        progress: 0,
        status_message: 'Queued',
        chunk_count: 0,
      },
    };
  },
  async retryVideo(id) {
    return {
      id,
      number: '1',
      title: 'Intro',
      original_filename: 'intro.mp4',
      file_size_bytes: 1024,
      status: 'pending',
      progress: 0,
      status_message: 'Retrying',
      chunk_count: 0,
    };
  },
  async deleteVideo(id) {
    return { deleted: true, video_id: id };
  },
};

before(async () => {
  tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pymentor-node-test-'));
  repository = new HybridRepository({
    dbMode: 'sqlite',
    mongodbUri: '',
    sqlitePath: path.join(tempDir, 'test.db'),
  });
  await repository.init();

  const app = createExpressApp({
    config: {
      nodeEnv: 'test',
      corsOrigins: ['http://localhost:5173'],
      maxUploadSizeBytes: 5 * 1024 * 1024,
      serveStaticFrontend: false,
      frontendDistDir: path.join(tempDir, 'dist'),
    },
    repository,
    aiClient: fakeAiClient,
  });

  server = app.listen(0);
  const { port } = server.address();
  baseUrl = `http://127.0.0.1:${port}`;
});

after(async () => {
  await new Promise((resolve) => server.close(resolve));
  await repository.close();
  fs.rmSync(tempDir, { recursive: true, force: true });
});

test('GET /health and /ready return 200 with sqlite status', async () => {
  const health = await fetch(`${baseUrl}/health`);
  assert.equal(health.status, 200);
  const hJson = await health.json();
  assert.equal(hJson.status, 'ok');
  assert.equal(hJson.databases.sqlite, 'connected');

  const ready = await fetch(`${baseUrl}/ready`);
  assert.equal(ready.status, 200);
  const rJson = await ready.json();
  assert.equal(rJson.ai_engine.checks.embeddings_indexed, 16154);
});

test('POST /api/v1/questions persists to SQLite history and supports CRUD + clear', async () => {
  const qResp = await fetch(`${baseUrl}/api/v1/questions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: 'What is a Python list?' }),
  });
  assert.equal(qResp.status, 200);
  const qData = await qResp.json();
  assert.equal(qData.grounded, true);
  assert.ok(qData.history_id);
  assert.equal(lastAskPayload.question, 'What is a Python list?');

  const histResp = await fetch(`${baseUrl}/api/v1/history`);
  assert.equal(histResp.status, 200);
  const histData = await histResp.json();
  assert.equal(histData.total, 1);

  const delResp = await fetch(`${baseUrl}/api/v1/history/${qData.history_id}`, {
    method: 'DELETE',
  });
  assert.equal(delResp.status, 200);

  const clearResp = await fetch(`${baseUrl}/api/v1/history`, { method: 'DELETE' });
  assert.equal(clearResp.status, 200);
});

test('POST /api/v1/questions validates short input', async () => {
  const resp = await fetch(`${baseUrl}/api/v1/questions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: ' ' }),
  });
  assert.equal(resp.status, 400);
});

test('Video routes: list, upload, validate extension, get, retry, delete', async () => {
  const listResp = await fetch(`${baseUrl}/api/v1/videos`);
  assert.equal(listResp.status, 200);
  const listData = await listResp.json();
  assert.equal(listData.total, 1);

  // Reject unsupported extension
  const badForm = new FormData();
  badForm.append('file', new Blob(['bad'], { type: 'text/plain' }), 'malware.exe');
  const badResp = await fetch(`${baseUrl}/api/v1/videos`, { method: 'POST', body: badForm });
  assert.equal(badResp.status, 400);

  // Valid upload
  const goodForm = new FormData();
  goodForm.append('file', new Blob(['fake-video-bytes'], { type: 'video/mp4' }), 'lecture2.mp4');
  goodForm.append('number', '2');
  goodForm.append('title', 'Loops');
  const upResp = await fetch(`${baseUrl}/api/v1/videos`, { method: 'POST', body: goodForm });
  assert.equal(upResp.status, 202);
  const upData = await upResp.json();
  assert.equal(upData.video.id, 'vid-2');

  // Get single video
  const getResp = await fetch(`${baseUrl}/api/v1/videos/vid-1`);
  assert.equal(getResp.status, 200);

  // Retry video
  const retryResp = await fetch(`${baseUrl}/api/v1/videos/vid-1/retry`, { method: 'POST' });
  assert.equal(retryResp.status, 202);

  // Delete video
  const delResp = await fetch(`${baseUrl}/api/v1/videos/vid-1`, { method: 'DELETE' });
  assert.equal(delResp.status, 200);
});
