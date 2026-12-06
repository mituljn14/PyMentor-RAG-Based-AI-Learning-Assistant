export function createHealthController({ config, repository, aiClient }) {
  return {
    health(_req, res) {
      res.json({
        status: 'ok',
        service: 'pymentor-express-api',
        environment: config.nodeEnv,
        databases: repository.status(),
      });
    },

    async ready(_req, res) {
      const dbStatus = repository.status();
      let aiReady = null;
      try {
        aiReady = await aiClient.checkReady();
      } catch (err) {
        aiReady = { status: 'unreachable', error: err.message };
      }

      const sqliteOk = dbStatus.sqlite === 'connected';
      res.status(sqliteOk ? 200 : 503).json({
        status: sqliteOk ? 'ready' : 'degraded',
        databases: dbStatus,
        ai_engine: aiReady,
      });
    },
  };
}
