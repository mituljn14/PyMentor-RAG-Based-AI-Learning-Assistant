import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import multer from 'multer';
import { HttpError } from './errorHandler.js';

export const ALLOWED_EXTENSIONS = new Set(['.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v']);

export function createUploadMiddleware(maxUploadSizeBytes) {
  const uploadDir = path.join(os.tmpdir(), 'pymentor-express-uploads');
  fs.mkdirSync(uploadDir, { recursive: true });

  return multer({
    dest: uploadDir,
    limits: { fileSize: maxUploadSizeBytes },
    fileFilter: (_req, file, cb) => {
      const ext = path.extname(file.originalname || '').toLowerCase();
      if (!ALLOWED_EXTENSIONS.has(ext)) {
        cb(new HttpError(`Unsupported video extension '${ext}'.`, 400, 'validation_error'));
        return;
      }
      const mime = (file.mimetype || '').toLowerCase();
      if (mime && !mime.startsWith('video/') && mime !== 'application/octet-stream') {
        cb(new HttpError(`Unsupported content type '${mime}'.`, 400, 'validation_error'));
        return;
      }
      cb(null, true);
    },
  });
}
