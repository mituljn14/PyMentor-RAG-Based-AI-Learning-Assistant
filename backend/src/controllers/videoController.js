import fs from 'node:fs';
import { HttpError } from '../middleware/errorHandler.js';
import { AIServiceError } from '../services/aiClient.js';

export function createVideoController({ repository, aiClient }) {
  return {
    async listVideos(_req, res, next) {
      try {
        const data = await aiClient.listVideos();
        await repository.syncVideos(data.videos || []);
        res.json(data);
      } catch (err) {
        if (err instanceof AIServiceError && err.statusCode === 503) {
          const cached = await repository.sqlite.listVideos();
          return res.json({ videos: cached, total: cached.length, cached: true });
        }
        return next(err);
      }
    },

    async getVideo(req, res, next) {
      try {
        const video = await aiClient.getVideo(req.params.videoId);
        await repository.syncVideos([video]);
        res.json(video);
      } catch (err) {
        next(err);
      }
    },

    async uploadVideo(req, res, next) {
      const uploadedFile = req.file;
      try {
        if (!uploadedFile) {
          throw new HttpError('No video file provided.', 400, 'validation_error');
        }
        if (uploadedFile.size === 0) {
          throw new HttpError('Uploaded video file is empty.', 400, 'validation_error');
        }

        const result = await aiClient.uploadVideo({
          filePath: uploadedFile.path,
          originalName: uploadedFile.originalname,
          mimeType: uploadedFile.mimetype,
          title: req.body?.title,
          number: req.body?.number,
        });

        if (result.video) {
          await repository.syncVideos([result.video]);
        }

        return res.status(result.duplicate ? 200 : 202).json(result);
      } catch (err) {
        return next(err);
      } finally {
        if (uploadedFile?.path) {
          fs.unlink(uploadedFile.path, () => {});
        }
      }
    },

    async retryVideo(req, res, next) {
      try {
        const video = await aiClient.retryVideo(req.params.videoId);
        await repository.syncVideos([video]);
        res.status(202).json(video);
      } catch (err) {
        next(err);
      }
    },

    async deleteVideo(req, res, next) {
      try {
        const result = await aiClient.deleteVideo(req.params.videoId);
        await repository.deleteVideoRecord(req.params.videoId);
        res.json(result);
      } catch (err) {
        next(err);
      }
    },
  };
}
