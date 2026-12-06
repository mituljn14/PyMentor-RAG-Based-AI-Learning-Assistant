import multer from 'multer';
import { AIServiceError } from '../services/aiClient.js';

export class HttpError extends Error {
  constructor(message, statusCode = 400, code = 'bad_request', details = null) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.details = details;
  }
}

export function errorHandler(err, _req, res, _next) {
  if (err instanceof multer.MulterError && err.code === 'LIMIT_FILE_SIZE') {
    return res.status(413).json({
      error: { code: 'file_too_large', message: 'Uploaded video exceeds maximum allowed size.' },
    });
  }
  if (err instanceof HttpError || err instanceof AIServiceError) {
    return res.status(err.statusCode).json({
      error: { code: err.code, message: err.message, details: err.details || undefined },
    });
  }
  console.error('Unhandled Express error:', err);
  return res.status(500).json({
    error: { code: 'internal_server_error', message: 'An unexpected server error occurred.' },
  });
}
