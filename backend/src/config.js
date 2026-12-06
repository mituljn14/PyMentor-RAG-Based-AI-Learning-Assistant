import path from 'node:path';
import dotenv from 'dotenv';

dotenv.config({ path: path.resolve(process.cwd(), '..', '.env') });
dotenv.config();

const parseIntEnv = (value, fallback) => {
  const parsed = Number.parseInt(value, 10);
  return Number.isNaN(parsed) ? fallback : parsed;
};

export const config = {
  appName: process.env.APP_NAME || 'PyMentor',
  nodeEnv: process.env.NODE_ENV || process.env.APP_ENV || 'development',
  port: parseIntEnv(process.env.NODE_PORT || process.env.EXPRESS_PORT || process.env.BACKEND_PORT, 4000),
  aiServiceUrl: (process.env.AI_SERVICE_URL || 'http://127.0.0.1:5000').replace(/\/+$/, ''),
  internalApiToken: process.env.INTERNAL_API_TOKEN || '',
  dbMode: (process.env.EXPRESS_DB_MODE || 'auto').toLowerCase(),
  mongodbUri: process.env.MONGODB_URI || '',
  sqlitePath: path.resolve(process.cwd(), process.env.EXPRESS_SQLITE_PATH || '../data/pymentor.db'),
  corsOrigins: (process.env.CORS_ORIGINS || 'http://localhost:5173,http://127.0.0.1:5173')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean),
  maxUploadSizeBytes:
    parseIntEnv(process.env.MAX_UPLOAD_SIZE_MB || process.env.MAX_UPLOAD_SIZE, 500) * 1024 * 1024,
  requestTimeoutMs: parseIntEnv(process.env.OLLAMA_TIMEOUT_SECONDS, 180) * 1000,
  serveStaticFrontend: process.env.SERVE_REACT_BUILD === 'true',
  frontendDistDir: path.resolve(process.cwd(), '../frontend/dist'),
};
