import { HttpError } from '../middleware/errorHandler.js';

export function createQuestionController({ repository, aiClient }) {
  return {
    async askQuestion(req, res, next) {
      try {
        const question = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
        if (question.length < 2 || question.length > 2000) {
          throw new HttpError(
            'Question must be between 2 and 2000 characters.',
            400,
            'validation_error'
          );
        }

        const aiResult = await aiClient.askQuestion({
          question,
          top_k: req.body?.top_k,
          similarity_threshold: req.body?.similarity_threshold,
          mode: req.body?.mode,
        });

        const saved = await repository.addHistory({
          question: aiResult.question,
          answer: aiResult.answer,
          mode: aiResult.mode,
          grounded: aiResult.grounded,
          latency_ms: aiResult.latency_ms,
          sources: aiResult.sources,
        });

        return res.json({ ...aiResult, history_id: saved.id });
      } catch (err) {
        return next(err);
      }
    },

    async listHistory(req, res, next) {
      try {
        const limit = Math.max(1, Math.min(100, Number.parseInt(req.query.limit, 10) || 20));
        const history = await repository.listHistory(limit);
        res.json({ history, total: history.length, databases: repository.status() });
      } catch (err) {
        next(err);
      }
    },

    async deleteHistoryItem(req, res, next) {
      try {
        const deleted = await repository.deleteHistory(req.params.id);
        if (!deleted) {
          throw new HttpError('History entry not found.', 404, 'not_found');
        }
        return res.json({ deleted: true, id: req.params.id });
      } catch (err) {
        return next(err);
      }
    },

    async clearHistory(_req, res, next) {
      try {
        const removed = await repository.clearHistory();
        res.json({ cleared: true, removed });
      } catch (err) {
        next(err);
      }
    },
  };
}
