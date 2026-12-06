import fs from 'node:fs';
import path from 'node:path';
import sqlite3 from 'sqlite3';

function run(db, sql, params = []) {
  return new Promise((resolve, reject) => {
    db.run(sql, params, function onRun(err) {
      if (err) reject(err);
      else resolve({ lastID: this.lastID, changes: this.changes });
    });
  });
}

function all(db, sql, params = []) {
  return new Promise((resolve, reject) => {
    db.all(sql, params, (err, rows) => {
      if (err) reject(err);
      else resolve(rows);
    });
  });
}

function get(db, sql, params = []) {
  return new Promise((resolve, reject) => {
    db.get(sql, params, (err, row) => {
      if (err) reject(err);
      else resolve(row || null);
    });
  });
}

export class SqliteStore {
  constructor(dbPath) {
    this.dbPath = dbPath;
    this.db = null;
  }

  async init() {
    fs.mkdirSync(path.dirname(this.dbPath), { recursive: true });
    this.db = await new Promise((resolve, reject) => {
      const instance = new sqlite3.Database(this.dbPath, (err) => {
        if (err) reject(err);
        else resolve(instance);
      });
    });

    await run(this.db, 'PRAGMA journal_mode=WAL;');
    await run(
      this.db,
      `CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        mode TEXT,
        timestamp TEXT NOT NULL
      )`
    );
    await run(
      this.db,
      `CREATE TABLE IF NOT EXISTS express_videos (
        id TEXT PRIMARY KEY,
        number TEXT NOT NULL,
        title TEXT NOT NULL,
        original_filename TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL,
        duration_seconds REAL,
        status TEXT NOT NULL DEFAULT 'pending',
        progress INTEGER NOT NULL DEFAULT 0,
        status_message TEXT NOT NULL DEFAULT 'Queued for processing',
        error_message TEXT,
        retry_count INTEGER NOT NULL DEFAULT 0,
        chunk_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      )`
    );
  }

  async ping() {
    await get(this.db, 'SELECT 1 AS ok');
    return true;
  }

  async addHistory({ question, answer, mode, timestamp }) {
    const res = await run(
      this.db,
      'INSERT INTO chat_history (question, answer, mode, timestamp) VALUES (?, ?, ?, ?)',
      [question, answer, mode, timestamp]
    );
    return { id: res.lastID, question, answer, mode, timestamp };
  }

  async listHistory(limit = 20) {
    return all(
      this.db,
      'SELECT id, question, answer, mode, timestamp FROM chat_history ORDER BY id DESC LIMIT ?',
      [limit]
    );
  }

  async deleteHistory(id) {
    const res = await run(this.db, 'DELETE FROM chat_history WHERE id = ?', [id]);
    return res.changes > 0;
  }

  async clearHistory() {
    const res = await run(this.db, 'DELETE FROM chat_history');
    return res.changes;
  }

  async upsertVideo(video) {
    const now = new Date().toISOString();
    await run(
      this.db,
      `INSERT INTO express_videos (
        id, number, title, original_filename, file_size_bytes, duration_seconds,
        status, progress, status_message, error_message, retry_count, chunk_count, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        status=excluded.status,
        progress=excluded.progress,
        status_message=excluded.status_message,
        error_message=excluded.error_message,
        duration_seconds=excluded.duration_seconds,
        retry_count=excluded.retry_count,
        chunk_count=excluded.chunk_count,
        updated_at=excluded.updated_at`,
      [
        video.id,
        video.number,
        video.title,
        video.original_filename,
        video.file_size_bytes,
        video.duration_seconds ?? null,
        video.status,
        video.progress ?? 0,
        video.status_message ?? '',
        video.error_message ?? null,
        video.retry_count ?? 0,
        video.chunk_count ?? 0,
        video.created_at || now,
        video.updated_at || now,
      ]
    );
    return video;
  }

  async listVideos(limit = 50) {
    return all(
      this.db,
      'SELECT * FROM express_videos ORDER BY updated_at DESC LIMIT ?',
      [limit]
    );
  }

  async deleteVideo(id) {
    const res = await run(this.db, 'DELETE FROM express_videos WHERE id = ?', [id]);
    return res.changes > 0;
  }

  async close() {
    if (!this.db) return;
    await new Promise((resolve, reject) => {
      this.db.close((err) => (err ? reject(err) : resolve()));
    });
    this.db = null;
  }
}
