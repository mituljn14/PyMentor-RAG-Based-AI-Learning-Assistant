import fs from 'node:fs';
import path from 'node:path';
import cors from 'cors';
import express from 'express';
import helmet from 'helmet';
import morgan from 'morgan';
import { createHealthController } from './controllers/healthController.js';
import { createQuestionController } from './controllers/questionController.js';
import { createVideoController } from './controllers/videoController.js';
import { errorHandler } from './middleware/errorHandler.js';
import { createUploadMiddleware } from './middleware/upload.js';
import { createApiRouter } from './routes/index.js';

export function createExpressApp({ config, repository, aiClient }) {
  const app = express();

  app.use(helmet({ contentSecurityPolicy: false }));
  app.use(
    cors({
      origin: config.corsOrigins.length ? config.corsOrigins : true,
      credentials: true,
    })
  );
  app.use(express.json({ limit: '2mb' }));
  if (config.nodeEnv !== 'test') {
    app.use(morgan('combined'));
  }

  const uploadMiddleware = createUploadMiddleware(config.maxUploadSizeBytes);
  const healthController = createHealthController({ config, repository, aiClient });
  const questionController = createQuestionController({ repository, aiClient });
  const videoController = createVideoController({ repository, aiClient });

  app.use(
    createApiRouter({
      healthController,
      questionController,
      videoController,
      uploadMiddleware,
    })
  );

  if (config.serveStaticFrontend && fs.existsSync(config.frontendDistDir)) {
    app.use(express.static(config.frontendDistDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(config.frontendDistDir, 'index.html'));
    });
  }

  app.use(errorHandler);
  return app;
}
