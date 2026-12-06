import mongoose from 'mongoose';
import { HistoryModel, VideoModel } from '../models/mongoModels.js';
import { SqliteStore } from './sqliteStore.js';

function formatTimestamp(date = new Date()) {
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours()
  )}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

export class HybridRepository {
  constructor({ dbMode, mongodbUri, sqlitePath }) {
    this.dbMode = dbMode;
    this.mongodbUri = mongodbUri;
    this.sqlite = new SqliteStore(sqlitePath);
    this.mongoConnected = false;
  }

  async init() {
    await this.sqlite.init();

    const shouldConnectMongo =
      this.mongodbUri && (this.dbMode === 'mongo' || this.dbMode === 'dual' || this.dbMode === 'auto');

    if (shouldConnectMongo) {
      try {
        await mongoose.connect(this.mongodbUri, { serverSelectionTimeoutMS: 3000 });
        this.mongoConnected = true;
      } catch (err) {
        if (this.dbMode === 'mongo') {
          throw err;
        }
        // In auto/dual mode, gracefully fall back to SQLite when MongoDB is not running
        this.mongoConnected = false;
      }
    }
  }

  status() {
    return {
      sqlite: this.sqlite.db ? 'connected' : 'disconnected',
      mongodb: this.mongoConnected ? 'connected' : 'not_connected',
      activePrimary: this.mongoConnected ? 'mongodb+sqlite' : 'sqlite',
    };
  }

  async addHistory(entry) {
    const timestamp = entry.timestamp || formatTimestamp();
    const sqliteRecord = await this.sqlite.addHistory({
      question: entry.question,
      answer: entry.answer,
      mode: entry.mode || 'Concise',
      timestamp,
    });

    if (this.mongoConnected) {
      const doc = await HistoryModel.create({
        question: entry.question,
        answer: entry.answer,
        mode: entry.mode || 'Concise',
        grounded: Boolean(entry.grounded),
        latencyMs: entry.latency_ms || 0,
        sources: entry.sources || [],
        timestamp,
      });
      return {
        id: String(doc._id),
        sqliteId: sqliteRecord.id,
        question: doc.question,
        answer: doc.answer,
        mode: doc.mode,
        grounded: doc.grounded,
        sources: doc.sources,
        timestamp: doc.timestamp,
      };
    }

    return {
      ...sqliteRecord,
      grounded: Boolean(entry.grounded),
      sources: entry.sources || [],
    };
  }

  async listHistory(limit = 20) {
    if (this.mongoConnected) {
      const docs = await HistoryModel.find().sort({ createdAt: -1 }).limit(limit).lean();
      return docs.map((d) => ({
        id: String(d._id),
        question: d.question,
        answer: d.answer,
        mode: d.mode,
        grounded: d.grounded,
        sources: d.sources || [],
        timestamp: d.timestamp,
      }));
    }
    return this.sqlite.listHistory(limit);
  }

  async deleteHistory(id) {
    if (this.mongoConnected && mongoose.Types.ObjectId.isValid(id)) {
      const deleted = await HistoryModel.findByIdAndDelete(id);
      return Boolean(deleted);
    }
    const numericId = Number.parseInt(id, 10);
    if (Number.isNaN(numericId)) return false;
    return this.sqlite.deleteHistory(numericId);
  }

  async clearHistory() {
    let removed = await this.sqlite.clearHistory();
    if (this.mongoConnected) {
      const res = await HistoryModel.deleteMany({});
      removed = res.deletedCount ?? removed;
    }
    return removed;
  }

  async syncVideos(videos = []) {
    for (const video of videos) {
      await this.sqlite.upsertVideo(video);
      if (this.mongoConnected) {
        await VideoModel.findOneAndUpdate(
          { videoId: video.id },
          {
            videoId: video.id,
            number: video.number,
            title: video.title,
            originalFilename: video.original_filename,
            fileSizeBytes: video.file_size_bytes,
            durationSeconds: video.duration_seconds ?? null,
            status: video.status,
            progress: video.progress,
            statusMessage: video.status_message,
            errorMessage: video.error_message ?? null,
            retryCount: video.retry_count ?? 0,
            chunkCount: video.chunk_count ?? 0,
          },
          { upsert: true, new: true }
        );
      }
    }
  }

  async deleteVideoRecord(videoId) {
    await this.sqlite.deleteVideo(videoId);
    if (this.mongoConnected) {
      await VideoModel.deleteOne({ videoId });
    }
  }

  async close() {
    await this.sqlite.close();
    if (this.mongoConnected) {
      await mongoose.disconnect();
      this.mongoConnected = false;
    }
  }
}
