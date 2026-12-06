export async function fetchReadiness() {
  const res = await fetch('/ready');
  return res.json();
}

export async function fetchHistory(limit = 20) {
  const res = await fetch(`/api/v1/history?limit=${limit}`);
  if (!res.ok) throw new Error('Failed to load chat history');
  return res.json();
}

export async function deleteHistoryEntry(id) {
  const res = await fetch(`/api/v1/history/${encodeURIComponent(id)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to delete history entry');
  return res.json();
}

export async function clearAllHistory() {
  const res = await fetch('/api/v1/history', { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to clear chat history');
  return res.json();
}

export async function askQuestion(question) {
  const res = await fetch('/api/v1/questions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error?.message || 'Failed to generate answer');
  }
  return data;
}

export async function fetchVideos() {
  const res = await fetch('/api/v1/videos');
  if (!res.ok) throw new Error('Failed to fetch videos');
  return res.json();
}

export function uploadVideoWithProgress(formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/v1/videos');

    xhr.upload.addEventListener('progress', (evt) => {
      if (evt.lengthComputable && onProgress) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    });

    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          reject(new Error(data?.error?.message || 'Video upload failed'));
        }
      } catch {
        reject(new Error('Invalid server response during upload'));
      }
    };

    xhr.onerror = () => reject(new Error('Network error during video upload'));
    xhr.send(formData);
  });
}

export async function retryVideo(videoId) {
  const res = await fetch(`/api/v1/videos/${encodeURIComponent(videoId)}/retry`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error('Failed to retry video');
  return res.json();
}

export async function deleteVideo(videoId) {
  const res = await fetch(`/api/v1/videos/${encodeURIComponent(videoId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to delete video');
  return res.json();
}
