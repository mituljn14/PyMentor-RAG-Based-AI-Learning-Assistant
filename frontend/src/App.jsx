import React, { useEffect, useRef, useState } from 'react';
import {
  askQuestion,
  clearAllHistory,
  deleteHistoryEntry,
  deleteVideo,
  fetchHistory,
  fetchReadiness,
  fetchVideos,
  retryVideo,
  uploadVideoWithProgress,
} from './api.js';

const SUGGESTIONS = [
  'What is a Python list?',
  'Explain inheritance in detail',
  'How does exception handling work?',
  'How do you open a file in Python?',
];

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [activeTab, setActiveTab] = useState('history');

  const [readiness, setReadiness] = useState(null);
  const [history, setHistory] = useState([]);
  const [videos, setVideos] = useState([]);
  const [selectedHistory, setSelectedHistory] = useState(null);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);
  const [chatError, setChatError] = useState('');

  const [selectedFile, setSelectedFile] = useState(null);
  const [videoNumber, setVideoNumber] = useState('');
  const [videoTitle, setVideoTitle] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [uploadError, setUploadError] = useState('');
  const [uploadSuccess, setUploadSuccess] = useState('');

  const chatEndRef = useRef(null);
  const fileInputRef = useRef(null);

  const loadInitialData = async () => {
    try {
      const [readyData, histData, vidData] = await Promise.allSettled([
        fetchReadiness(),
        fetchHistory(),
        fetchVideos(),
      ]);
      if (readyData.status === 'fulfilled') setReadiness(readyData.value);
      if (histData.status === 'fulfilled') setHistory(histData.value.history || []);
      if (vidData.status === 'fulfilled') setVideos(vidData.value.videos || []);
    } catch {
      // Handled per-section
    }
  };

  useEffect(() => {
    loadInitialData();
  }, []);

  // Poll video status while any video is processing
  useEffect(() => {
    const hasActive = videos.some((v) => v.status !== 'completed' && v.status !== 'failed');
    if (!hasActive) return undefined;
    const timer = setTimeout(async () => {
      try {
        const data = await fetchVideos();
        setVideos(data.videos || []);
        const ready = await fetchReadiness();
        setReadiness(ready);
      } catch {
        // Ignore transient polling failures
      }
    }, 4000);
    return () => clearTimeout(timer);
  }, [videos]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, asking]);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === 'Escape') setSelectedHistory(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const indexedChunks = readiness?.ai_engine?.checks?.embeddings_indexed ?? 0;
  const activeDb = readiness?.databases?.activePrimary || 'sqlite';

  const handleAsk = async (e) => {
    e?.preventDefault();
    const cleaned = question.trim();
    setChatError('');
    if (cleaned.length < 2) {
      setChatError('Please enter at least 2 characters.');
      return;
    }

    setAsking(true);
    try {
      const result = await askQuestion(cleaned);
      setMessages((prev) => [
        ...prev,
        { role: 'user', text: cleaned, mode: result.mode },
        {
          role: 'bot',
          text: result.answer,
          sources: result.sources || [],
          grounded: result.grounded,
          latencyMs: result.latency_ms,
        },
      ]);
      setQuestion('');
      const histData = await fetchHistory();
      setHistory(histData.history || []);
    } catch (err) {
      setChatError(err.message || 'Unable to generate answer.');
    } finally {
      setAsking(false);
    }
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    setUploadError('');
    setUploadSuccess('');

    if (!selectedFile) {
      setUploadError('Please select a video file first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', selectedFile);
    if (videoNumber.trim()) formData.append('number', videoNumber.trim());
    if (videoTitle.trim()) formData.append('title', videoTitle.trim());

    setUploading(true);
    setUploadPct(0);
    try {
      const res = await uploadVideoWithProgress(formData, setUploadPct);
      setUploadSuccess(
        res.duplicate
          ? `Already indexed: ${res.video.title}`
          : `Queued for processing: ${res.video.title}`
      );
      setSelectedFile(null);
      setVideoNumber('');
      setVideoTitle('');
      if (fileInputRef.current) fileInputRef.current.value = '';
      const vidData = await fetchVideos();
      setVideos(vidData.videos || []);
    } catch (err) {
      setUploadError(err.message || 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteHistory = async (id, e) => {
    e.stopPropagation();
    if (!window.confirm('Delete this history entry?')) return;
    await deleteHistoryEntry(id);
    setHistory((prev) => prev.filter((item) => item.id !== id));
  };

  const handleClearHistory = async () => {
    if (!window.confirm('Clear all chat history?')) return;
    await clearAllHistory();
    setHistory([]);
  };

  const handleRetryVideo = async (videoId) => {
    await retryVideo(videoId);
    const vidData = await fetchVideos();
    setVideos(vidData.videos || []);
  };

  const handleDeleteVideo = async (videoId) => {
    if (!window.confirm('Delete this video and its indexed embeddings?')) return;
    await deleteVideo(videoId);
    const vidData = await fetchVideos();
    setVideos(vidData.videos || []);
    const ready = await fetchReadiness();
    setReadiness(ready);
  };

  return (
    <div className="app-shell">
      {sidebarOpen && (
        <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />
      )}

      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`} aria-label="Navigation sidebar">
        <div className="sidebar-tabs" role="tablist">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
            onClick={() => setActiveTab('history')}
          >
            History
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'videos' ? 'active' : ''}`}
            onClick={() => setActiveTab('videos')}
          >
            Videos ({videos.length})
          </button>
        </div>

        {activeTab === 'history' ? (
          <div className="sidebar-panel">
            <div className="sidebar-header">
              <span className="sidebar-title">Chat History</span>
              {history.length > 0 && (
                <button type="button" className="clear-btn" onClick={handleClearHistory}>
                  Clear all
                </button>
              )}
            </div>
            <div className="scroll-list">
              {history.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon">📭</div>
                  No history yet. Ask your first question!
                </div>
              ) : (
                history.map((item) => (
                  <div
                    key={item.id}
                    className="history-item"
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedHistory(item)}
                    onKeyDown={(e) => e.key === 'Enter' && setSelectedHistory(item)}
                  >
                    <div className="q-text">{item.question}</div>
                    <div className="meta">
                      <span className="timestamp">{item.timestamp}</span>
                      {item.mode && (
                        <span className={`mode-badge ${item.mode.toLowerCase()}`}>
                          {item.mode}
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      className="del-btn"
                      aria-label="Delete entry"
                      onClick={(e) => handleDeleteHistory(item.id, e)}
                    >
                      ✕
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        ) : (
          <div className="sidebar-panel">
            <div className="sidebar-header">
              <span className="sidebar-title">Upload &amp; Index Video</span>
            </div>

            <form className="upload-form" onSubmit={handleUpload}>
              <label className="file-drop">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".mp4,.mkv,.avi,.mov,.webm,.m4v"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
                <span className="file-label">
                  {selectedFile ? selectedFile.name : 'Choose a video (.mp4, .mkv, .mov...)'}
                </span>
              </label>

              <div className="upload-fields">
                <input
                  type="text"
                  placeholder="Lesson # (optional)"
                  value={videoNumber}
                  onChange={(e) => setVideoNumber(e.target.value)}
                />
                <input
                  type="text"
                  placeholder="Title (optional)"
                  value={videoTitle}
                  onChange={(e) => setVideoTitle(e.target.value)}
                />
              </div>

              <button type="submit" className="upload-btn" disabled={uploading}>
                {uploading ? `Uploading... ${uploadPct}%` : 'Upload & Process'}
              </button>

              {uploading && (
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${uploadPct}%` }} />
                </div>
              )}
              {uploadError && <div className="inline-alert error">{uploadError}</div>}
              {uploadSuccess && <div className="inline-alert success">{uploadSuccess}</div>}
            </form>

            <div className="sidebar-subheader">
              <span>Processed Videos</span>
              <span className="chunks-pill">{indexedChunks} chunks</span>
            </div>

            <div className="scroll-list">
              {videos.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon">🎬</div>
                  No uploaded videos yet. You can still query {indexedChunks} pre-indexed chunks.
                </div>
              ) : (
                videos.map((v) => {
                  const active = v.status !== 'completed' && v.status !== 'failed';
                  return (
                    <div key={v.id} className="video-card">
                      <div className="video-card-top">
                        <div className="video-name" title={v.title}>
                          #{v.number} · {v.title}
                        </div>
                        <span className={`video-status status-${v.status}`}>{v.status}</span>
                      </div>
                      <div className="video-msg">{v.status_message}</div>
                      {active && (
                        <div className="progress-track small">
                          <div className="progress-fill" style={{ width: `${v.progress}%` }} />
                        </div>
                      )}
                      <div className="video-actions">
                        <span className="video-meta">{v.chunk_count} chunks</span>
                        <div className="video-btns">
                          {v.status === 'failed' && (
                            <button
                              type="button"
                              className="mini-btn"
                              onClick={() => handleRetryVideo(v.id)}
                            >
                              Retry
                            </button>
                          )}
                          <button
                            type="button"
                            className="mini-btn danger"
                            onClick={() => handleDeleteVideo(v.id)}
                          >
                            Delete
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </aside>

      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="menu-btn"
            aria-label="Open menu"
            onClick={() => setSidebarOpen(true)}
          >
            ☰
          </button>
          <div className="logo-mark">🎓</div>
          <div className="logo-text">
            <span>Py</span>Mentor
          </div>
          <div className="topbar-meta">
            <span className="index-badge">DB: {activeDb}</span>
            <span className="index-badge">{indexedChunks} chunks</span>
            <div className="status-pill">
              <div className="status-dot" />
              <span>{readiness?.ai_engine?.status === 'ready' ? 'MERN + RAG Ready' : 'API Ready'}</span>
            </div>
          </div>
        </header>

        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">🎓</div>
              <h2>
                Ask <span>PyMentor</span> anything
              </h2>
              <p>
                MERN stack intelligent tutoring powered by React, Express, MongoDB + SQLite,
                Whisper, BGE-M3, and Llama 3.2.
              </p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="suggestion-chip"
                    onClick={() => setQuestion(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg, idx) =>
              msg.role === 'user' ? (
                <div key={idx} className="msg-block">
                  <div className="msg-row user">
                    <div className="avatar user-av">U</div>
                    <div className="bubble">{msg.text}</div>
                  </div>
                  <div className="msg-meta end">
                    <span className={`mode-badge ${msg.mode?.toLowerCase()}`}>{msg.mode}</span>
                    <span>Asked</span>
                  </div>
                </div>
              ) : (
                <div key={idx} className="msg-block">
                  <div className="msg-row bot">
                    <div className="avatar bot-av">🎓</div>
                    <div className="bubble">{msg.text}</div>
                  </div>
                  {msg.sources?.length > 0 && (
                    <div className="sources-section">
                      <div className="sources-title">
                        Retrieved Video Sources ({msg.sources.length})
                      </div>
                      <div className="sources-grid">
                        {msg.sources.map((src, sIdx) => (
                          <div key={sIdx} className="source-card">
                            <div className="source-header">
                              <span className="source-video">
                                #{src.number} · {src.title}
                              </span>
                              <span className="source-score">
                                {(src.similarity_score * 100).toFixed(1)}% match
                              </span>
                            </div>
                            <div className="source-time">
                              Timestamp: {src.start}s – {src.end}s
                            </div>
                            <div className="source-text">{src.text}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  <div className="msg-meta">
                    <span>
                      PyMentor · {msg.grounded ? 'Grounded RAG' : 'No matching context'} ·{' '}
                      {msg.latencyMs} ms
                    </span>
                  </div>
                </div>
              )
            )
          )}
          <div ref={chatEndRef} />
        </section>

        <footer className="input-area">
          {chatError && <div className="inline-alert error">{chatError}</div>}
          <form onSubmit={handleAsk}>
            <div className="input-wrap">
              <textarea
                rows="1"
                placeholder="Ask a question about your uploaded or indexed videos..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleAsk();
                  }
                }}
              />
              <button type="submit" className="send-btn" disabled={asking} aria-label="Send">
                {asking ? <span className="spinner" /> : '➤'}
              </button>
            </div>
          </form>
          <div className="input-hint">
            Start with &ldquo;Explain&rdquo; or &ldquo;How&rdquo; for detailed answers · Enter to send
          </div>
        </footer>
      </main>

      {selectedHistory && (
        <div
          className="detail-overlay"
          onClick={(e) => e.target === e.currentTarget && setSelectedHistory(null)}
        >
          <div className="detail-modal">
            <div className="detail-header">
              <h3>📖 Past Conversation</h3>
              <button
                type="button"
                className="close-modal"
                onClick={() => setSelectedHistory(null)}
              >
                ✕
              </button>
            </div>
            <div className="detail-body">
              <div className="detail-q">{selectedHistory.question}</div>
              <div className="detail-a">{selectedHistory.answer}</div>
              <div className="detail-ts">
                {selectedHistory.timestamp}
                {selectedHistory.mode ? ` · Mode: ${selectedHistory.mode}` : ''}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
