// PyMentor Vanilla JS Controller (no framework dependencies)

function toggleSidebar(open) {
  const sidebar = document.getElementById('sidebar');
  const backdrop = document.getElementById('sidebarBackdrop');
  if (!sidebar || !backdrop) return;
  sidebar.classList.toggle('open', open);
  backdrop.classList.toggle('open', open);
}

function switchSidebarTab(tab) {
  const isHistory = tab === 'history';
  document.getElementById('tabHistoryBtn').classList.toggle('active', isHistory);
  document.getElementById('tabVideosBtn').classList.toggle('active', !isHistory);
  document.getElementById('panelHistory').classList.toggle('active', isHistory);
  document.getElementById('panelVideos').classList.toggle('active', !isHistory);
}

function showDetail(idx) {
  const historyData = window.PYMENTOR_HISTORY || [];
  const item = historyData[idx];
  if (!item) return;
  document.getElementById('detailQ').textContent = item.q;
  document.getElementById('detailA').textContent = item.a;
  document.getElementById('detailTs').textContent =
    item.ts + (item.mode ? ' · Mode: ' + item.mode : '');
  document.getElementById('detailOverlay').classList.add('open');
}

function closeDetailModal() {
  document.getElementById('detailOverlay').classList.remove('open');
}

function closeDetail(e) {
  if (e.target === document.getElementById('detailOverlay')) {
    closeDetailModal();
  }
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeDetailModal();
});

function fillQuery(btn) {
  const input = document.getElementById('questionInput');
  input.value = btn.textContent;
  autoResize(input);
  input.focus();
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    document.getElementById('chatForm').requestSubmit();
  }
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str == null ? '' : String(str);
  return div.innerHTML;
}

function setSendingState(sending) {
  const btn = document.getElementById('sendBtn');
  const icon = document.getElementById('sendIcon');
  const spinner = document.getElementById('sendSpinner');
  btn.disabled = sending;
  icon.hidden = sending;
  spinner.hidden = !sending;
}

function appendChatMessage(question, payload) {
  const chatArea = document.getElementById('chatArea');
  const welcome = document.getElementById('welcomeState');
  if (welcome) welcome.remove();

  const userBlock = document.createElement('div');
  userBlock.className = 'msg-block';
  userBlock.innerHTML = `
    <div class="msg-row user">
      <div class="avatar user-av">U</div>
      <div class="bubble">${escapeHtml(question)}</div>
    </div>
    <div class="msg-meta" style="justify-content:flex-end;">
      <span class="mode-badge ${escapeHtml((payload.mode || '').toLowerCase())}">${escapeHtml(payload.mode || '')}</span>
      <span>Just now</span>
    </div>
  `;
  chatArea.appendChild(userBlock);

  const sourcesHtml = (payload.sources || []).length
    ? `
      <div class="sources-section">
        <div class="sources-title">Retrieved Video Sources (${payload.sources.length})</div>
        <div class="sources-grid">
          ${payload.sources
            .map(
              (src) => `
              <div class="source-card">
                <div class="source-header">
                  <span class="source-video">#${escapeHtml(src.number)} · ${escapeHtml(src.title)}</span>
                  <span class="source-score">${(src.similarity_score * 100).toFixed(1)}% match</span>
                </div>
                <div class="source-time">Timestamp: ${src.start}s – ${src.end}s</div>
                <div class="source-text">${escapeHtml(src.text)}</div>
              </div>
            `
            )
            .join('')}
        </div>
      </div>
    `
    : '';

  const botBlock = document.createElement('div');
  botBlock.className = 'msg-block';
  botBlock.innerHTML = `
    <div class="msg-row bot">
      <div class="avatar bot-av">🎓</div>
      <div class="bubble">${escapeHtml(payload.answer)}</div>
    </div>
    ${sourcesHtml}
    <div class="msg-meta">
      <span>PyMentor · ${payload.grounded ? 'Grounded RAG' : 'No matching context'} · ${payload.latency_ms} ms</span>
    </div>
  `;
  chatArea.appendChild(botBlock);
  chatArea.scrollTop = chatArea.scrollHeight;
}

// Intercept chat form for smooth async UX with loading state
const chatForm = document.getElementById('chatForm');
if (chatForm) {
  chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('questionInput');
    const errorBox = document.getElementById('chatError');
    const question = input.value.trim();

    errorBox.hidden = true;
    if (question.length < 2) {
      errorBox.textContent = 'Please enter at least 2 characters.';
      errorBox.hidden = false;
      return;
    }

    setSendingState(true);
    try {
      const resp = await fetch('/api/v1/questions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error?.message || 'Failed to generate answer.');
      }
      appendChatMessage(question, data);
      input.value = '';
      autoResize(input);
    } catch (err) {
      errorBox.textContent = err.message || 'Request failed. Please check Ollama availability.';
      errorBox.hidden = false;
    } finally {
      setSendingState(false);
    }
  });
}

// File input label update
const fileInput = document.getElementById('videoFileInput');
if (fileInput) {
  fileInput.addEventListener('change', () => {
    const label = document.getElementById('fileLabel');
    if (fileInput.files && fileInput.files.length > 0) {
      label.textContent = fileInput.files[0].name;
    }
  });
}

// Video upload with XHR upload progress bar
const uploadForm = document.getElementById('uploadForm');
if (uploadForm) {
  uploadForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const errorBox = document.getElementById('uploadError');
    const successBox = document.getElementById('uploadSuccess');
    const progressWrap = document.getElementById('uploadProgressWrap');
    const progressFill = document.getElementById('uploadProgressFill');
    const progressText = document.getElementById('uploadProgressText');
    const submitBtn = document.getElementById('uploadSubmitBtn');

    errorBox.hidden = true;
    successBox.hidden = true;

    if (!fileInput.files || fileInput.files.length === 0) {
      errorBox.textContent = 'Please choose a video file first.';
      errorBox.hidden = false;
      return;
    }

    const formData = new FormData(uploadForm);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/v1/videos');

    submitBtn.disabled = true;
    progressWrap.hidden = false;
    progressFill.style.width = '0%';
    progressText.textContent = 'Uploading... 0%';

    xhr.upload.addEventListener('progress', (evt) => {
      if (evt.lengthComputable) {
        const pct = Math.round((evt.loaded / evt.total) * 100);
        progressFill.style.width = `${pct}%`;
        progressText.textContent = `Uploading... ${pct}%`;
      }
    });

    xhr.onload = () => {
      submitBtn.disabled = false;
      try {
        const res = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) {
          progressText.textContent = res.duplicate
            ? 'Video already indexed (deduplicated).'
            : 'Uploaded! Processing in background...';
          successBox.textContent = res.duplicate
            ? `Already indexed: ${res.video.title}`
            : `Queued: ${res.video.title}`;
          successBox.hidden = false;
          uploadForm.reset();
          document.getElementById('fileLabel').textContent = 'Choose a video file (.mp4, .mkv, .mov...)';
          refreshVideos();
        } else {
          progressWrap.hidden = true;
          errorBox.textContent = res?.error?.message || 'Upload failed.';
          errorBox.hidden = false;
        }
      } catch {
        progressWrap.hidden = true;
        errorBox.textContent = 'Unexpected server response during upload.';
        errorBox.hidden = false;
      }
    };

    xhr.onerror = () => {
      submitBtn.disabled = false;
      progressWrap.hidden = true;
      errorBox.textContent = 'Network error while uploading video.';
      errorBox.hidden = false;
    };

    xhr.send(formData);
  });
}

async function refreshVideos() {
  try {
    const resp = await fetch('/api/v1/videos');
    if (!resp.ok) return;
    const data = await resp.json();
    const videos = data.videos || [];
    document.getElementById('videoCountBadge').textContent = videos.length;
    const list = document.getElementById('videoList');
    if (!videos.length) {
      list.innerHTML = '<div class="empty-history"><div class="icon">🎬</div>No uploaded videos yet.</div>';
      return;
    }

    list.innerHTML = videos
      .map((v) => {
        const inProgress = v.status !== 'completed' && v.status !== 'failed';
        const retryBtn =
          v.status === 'failed'
            ? `<button type="button" class="mini-btn" onclick="retryVideo('${escapeHtml(v.id)}')">Retry</button>`
            : '';
        const progBar = inProgress
          ? `<div class="progress-track small"><div class="progress-fill" style="width:${v.progress}%"></div></div>`
          : '';
        return `
          <div class="video-card" data-video-id="${escapeHtml(v.id)}">
            <div class="video-card-top">
              <div class="video-name" title="${escapeHtml(v.title)}">#${escapeHtml(v.number)} · ${escapeHtml(v.title)}</div>
              <span class="video-status status-${escapeHtml(v.status)}">${escapeHtml(v.status)}</span>
            </div>
            <div class="video-msg">${escapeHtml(v.status_message)}</div>
            ${progBar}
            <div class="video-actions">
              <span class="video-meta">${v.chunk_count} chunks</span>
              <div class="video-btns">
                ${retryBtn}
                <button type="button" class="mini-btn danger" onclick="deleteVideo('${escapeHtml(v.id)}')">Delete</button>
              </div>
            </div>
          </div>
        `;
      })
      .join('');

    const hasActive = videos.some((v) => v.status !== 'completed' && v.status !== 'failed');
    if (hasActive) {
      setTimeout(refreshVideos, 4000);
    }
  } catch {
    // Ignore transient polling failures
  }
}

async function retryVideo(videoId) {
  await fetch(`/api/v1/videos/${encodeURIComponent(videoId)}/retry`, { method: 'POST' });
  refreshVideos();
}

async function deleteVideo(videoId) {
  if (!confirm('Delete this video and its indexed embeddings?')) return;
  await fetch(`/api/v1/videos/${encodeURIComponent(videoId)}`, { method: 'DELETE' });
  refreshVideos();
}

window.addEventListener('load', () => {
  const area = document.getElementById('chatArea');
  if (area) area.scrollTop = area.scrollHeight;
  refreshVideos();
});
