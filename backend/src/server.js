import { createExpressApp } from './app.js';
import { config } from './config.js';
import { HybridRepository } from './repositories/hybridRepository.js';
import { PythonAIClient } from './services/aiClient.js';

async function start() {
  const repository = new HybridRepository({
    dbMode: config.dbMode,
    mongodbUri: config.mongodbUri,
    sqlitePath: config.sqlitePath,
  });
  await repository.init();

  const aiClient = new PythonAIClient(
    config.aiServiceUrl,
    config.requestTimeoutMs,
    config.internalApiToken
  );
  const app = createExpressApp({ config, repository, aiClient });

  const server = app.listen(config.port, () => {
    console.log(
      `[PyMentor Express API] listening on http://0.0.0.0:${config.port} | DB:`,
      repository.status(),
      `| AI Engine: ${config.aiServiceUrl}`
    );
  });

  const shutdown = async () => {
    server.close(async () => {
      await repository.close();
      process.exit(0);
    });
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

start().catch((err) => {
  console.error('Failed to start PyMentor Express API:', err);
  process.exit(1);
});
