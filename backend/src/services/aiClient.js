import fs from 'node:fs';

export class AIServiceError extends Error {
  constructor(message, statusCode = 502, code = 'ai_service_error', details = null) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.details = details;
  }
}

export class PythonAIClient {
  constructor(baseUrl, timeoutMs = 180000, internalToken = '') {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.timeoutMs = timeoutMs;
    this.internalToken = internalToken || '';
  }

  _buildHeaders(extra = {}) {
    const headers = { ...extra };
    if (this.internalToken) {
      headers['X-Internal-Token'] = this.internalToken;
    }
    return headers;
  }

  async _requestJson(endpoint, options = {}) {
    let response;
    try {
      response = await fetch(`${this.baseUrl}${endpoint}`, {
        ...options,
        headers: this._buildHeaders(options.headers),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      throw new AIServiceError(
        `AI service unreachable at ${this.baseUrl}: ${err.message}`,
        503,
        'ai_service_unavailable'
      );
    }

    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new AIServiceError(
        `Invalid JSON from AI service (HTTP ${response.status})`,
        502,
        'ai_service_bad_response'
      );
    }

    if (!response.ok) {
      const msg = payload?.error?.message || `AI service failed with HTTP ${response.status}`;
      const code = payload?.error?.code || 'ai_service_error';
      throw new AIServiceError(msg, response.status, code, payload?.error?.details || null);
    }

    return payload;
  }

  async checkReady() {
    return this._requestJson('/ready', { method: 'GET' });
  }

  async askQuestion(body) {
    return this._requestJson('/api/v1/questions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...body, persist_history: false }),
    });
  }

  async listVideos() {
    return this._requestJson('/api/v1/videos', { method: 'GET' });
  }

  async getVideo(videoId) {
    return this._requestJson(`/api/v1/videos/${encodeURIComponent(videoId)}`, { method: 'GET' });
  }

  async retryVideo(videoId) {
    return this._requestJson(`/api/v1/videos/${encodeURIComponent(videoId)}/retry`, {
      method: 'POST',
    });
  }

  async deleteVideo(videoId) {
    return this._requestJson(`/api/v1/videos/${encodeURIComponent(videoId)}`, {
      method: 'DELETE',
    });
  }

  async uploadVideo({ filePath, originalName, mimeType, title, number }) {
    const form = new FormData();
    const blob = await fs.openAsBlob(filePath, { type: mimeType || 'video/mp4' });
    form.append('file', blob, originalName);
    if (title) form.append('title', title);
    if (number) form.append('number', number);

    return this._requestJson('/api/v1/videos', {
      method: 'POST',
      body: form,
    });
  }
}
