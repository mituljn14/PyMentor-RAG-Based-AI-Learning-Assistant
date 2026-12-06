import { Router } from 'express';

export function createApiRouter({
  healthController,
  questionController,
  videoController,
  uploadMiddleware,
}) {
  const router = Router();

  router.get('/health', healthController.health);
  router.get('/ready', healthController.ready);

  router.post('/api/v1/questions', questionController.askQuestion);
  router.get('/api/v1/history', questionController.listHistory);
  router.delete('/api/v1/history/:id', questionController.deleteHistoryItem);
  router.delete('/api/v1/history', questionController.clearHistory);

  router.get('/api/v1/videos', videoController.listVideos);
  router.post('/api/v1/videos', uploadMiddleware.single('file'), videoController.uploadVideo);
  router.get('/api/v1/videos/:videoId', videoController.getVideo);
  router.post('/api/v1/videos/:videoId/retry', videoController.retryVideo);
  router.delete('/api/v1/videos/:videoId', videoController.deleteVideo);

  return router;
}
