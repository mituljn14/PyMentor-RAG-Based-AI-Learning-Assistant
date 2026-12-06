import mongoose from 'mongoose';

const videoSchema = new mongoose.Schema(
  {
    videoId: { type: String, required: true, unique: true, index: true },
    number: { type: String, required: true },
    title: { type: String, required: true },
    originalFilename: { type: String, required: true },
    fileSizeBytes: { type: Number, required: true },
    durationSeconds: { type: Number, default: null },
    status: { type: String, default: 'pending', index: true },
    progress: { type: Number, default: 0 },
    statusMessage: { type: String, default: 'Queued for processing' },
    errorMessage: { type: String, default: null },
    retryCount: { type: Number, default: 0 },
    chunkCount: { type: Number, default: 0 },
  },
  { timestamps: true }
);

const historySchema = new mongoose.Schema(
  {
    question: { type: String, required: true },
    answer: { type: String, required: true },
    mode: { type: String, default: 'Concise' },
    grounded: { type: Boolean, default: true },
    latencyMs: { type: Number, default: 0 },
    sources: {
      type: [
        {
          chunk_id: mongoose.Schema.Types.Mixed,
          video_id: String,
          number: String,
          title: String,
          start: Number,
          end: Number,
          text: String,
          similarity_score: Number,
        },
      ],
      default: [],
    },
    timestamp: { type: String, required: true },
  },
  { timestamps: true }
);

export const VideoModel = mongoose.models.Video || mongoose.model('Video', videoSchema);
export const HistoryModel = mongoose.models.History || mongoose.model('History', historySchema);
