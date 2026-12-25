'use strict';

const token = document.querySelector('meta[name="collectkb-token"]')?.content || '';
let noticeTimer;

function feedback(message, error = false) {
  const box = document.querySelector('#feedback');
  if (!box) return;
  box.textContent = message;
  box.dataset.error = String(error);
  box.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { box.hidden = true; }, error ? 9000 : 4500);
}

async function post(url, body, multipart = false) {
  const headers = { 'X-CollectKB-Token': token };
  if (!multipart) headers['Content-Type'] = 'application/json';
  const res = await fetch(url, {
    method: 'POST',
    headers,
    body: multipart ? body : JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || '操作失败，请稍后重试');
  return data;
}

async function busy(el, fn) {
  if (el) el.disabled = true;
  try {
    await fn();
  } catch (err) {
    feedback(err.message || '请求失败，请刷新后重试', true);
  } finally {
    if (el) el.disabled = false;
  }
}

// 文件上传 / 补传媒体
document.querySelectorAll('.upload').forEach((input) => {
  input.addEventListener('change', async () => {
    if (!input.files[0]) return;
    const form = new FormData();
    form.append('file', input.files[0]);
    await busy(input, async () => {
      feedback('正在保存媒体文件…');
      const pid = input.dataset.id ? '?pid=' + encodeURIComponent(input.dataset.id) : '';
      const data = await post('/api/upload' + pid, form, true);
      location.href = '/collection/' + encodeURIComponent(data.id);
    });
    input.value = '';
  });
});

// 详情页标签切换
document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    document.querySelectorAll('.tab').forEach((t) => {
      const on = t.dataset.tab === target;
      t.classList.toggle('active', on);
      t.setAttribute('aria-selected', String(on));
    });
    document.querySelectorAll('.tab-panel').forEach((p) => {
      const on = p.dataset.panel === target;
      p.classList.toggle('active', on);
      p.hidden = !on;
    });
  });
});

// 视频时间戳精准跳转（支持笔记中的 ▶ MM:SS 与 URL ?t=秒数 直达）
function seekMedia(sha, seconds, autoPlay = true) {
  const media =
    [...document.querySelectorAll('video,audio')].find((el) => el.dataset.sha === sha) ||
    document.querySelector('video,audio');
  if (!media) {
    feedback('当前页面没有可播放的本地视频，可点击“重新下载原视频”。', true);
    return;
  }
  const target = Math.max(0, Number(seconds) || 0);
  const jump = () => {
    media.currentTime = target;
    media.scrollIntoView({ behavior: 'smooth', block: 'center' });
    if (autoPlay) {
      media.play().catch(() => feedback(`已定位到 ${Math.floor(target / 60)}:${String(Math.floor(target % 60)).padStart(2, '0')}，请点击播放`));
    }
  };
  if (media.readyState >= 1) jump();
  else media.addEventListener('loadedmetadata', jump, { once: true });
}

document.addEventListener('click', (event) => {
  const tsBtn = event.target.closest('.timestamp');
  if (tsBtn) {
    seekMedia(tsBtn.dataset.sha || '', tsBtn.dataset.time, true);
    return;
  }

  const compileBtn = event.target.closest('[data-compile-entry]');
  if (compileBtn) {
    busy(compileBtn, async () => {
      await post(`/api/collection/${encodeURIComponent(compileBtn.dataset.compileEntry)}/compile`);
      feedback('已加入优先整理队列，稍后刷新查看更新后的中文笔记。');
    });
    return;
  }

  const privacyBtn = event.target.closest('[data-privacy-entry]');
  if (privacyBtn) {
    busy(privacyBtn, async () => {
      const next = privacyBtn.dataset.nextPrivacy;
      await post(`/api/collection/${encodeURIComponent(privacyBtn.dataset.privacyEntry)}/privacy`, { privacy: next });
      feedback(next === 'local_only' ? '已设为仅本地隐私，不会发送至云端模型。' : '已允许使用云端模型整理。');
      setTimeout(() => location.reload(), 600);
    });
    return;
  }

  const aiVisBtn = event.target.closest('[data-ai-visible-entry]');
  if (aiVisBtn) {
    busy(aiVisBtn, async () => {
      const nextVisible = aiVisBtn.dataset.nextAiVisible === 'true';
      await post(`/api/collection/${encodeURIComponent(aiVisBtn.dataset.aiVisibleEntry)}/ai-visible`, { ai_visible: nextVisible });
      feedback(nextVisible ? '已开放给 AI MCP 检索，并锁定为人工设定。' : '已改为仅自己看，MCP 默认不再搜到该条。');
      setTimeout(() => location.reload(), 600);
    });
    return;
  }

  const redownloadBtn = event.target.closest('[data-redownload-entry]');
  if (redownloadBtn) {
    busy(redownloadBtn, async () => {
      const res = await post(`/api/collection/${encodeURIComponent(redownloadBtn.dataset.redownloadEntry)}/redownload`);
      feedback(res.queued ? '已排入原视频重新下载队列，下载完成后将永久保留本机。' : '未找到待补回的视频任务。');
    });
    return;
  }

  const retryBtn = event.target.closest('[data-retry-entry]');
  if (retryBtn) {
    busy(retryBtn, async () => {
      const reanalyze = retryBtn.dataset.reanalyze === 'true';
      await post(`/api/collection/${encodeURIComponent(retryBtn.dataset.retryEntry)}/retry?reanalyze=${reanalyze}`);
      feedback('已加入媒体重试队列。');
    });
    return;
  }

  const compileAct = event.target.closest('[data-compile-action]');
  if (compileAct) {
    busy(compileAct, async () => {
      await post('/api/compile/' + compileAct.dataset.compileAction);
      feedback('整理队列状态已更新。');
      if (document.querySelector('#live-status')) await refreshStatus();
    });
    return;
  }

  const taskAct = event.target.closest('[data-task-action]');
  if (taskAct) {
    busy(taskAct, async () => {
      await post('/api/tasks/' + taskAct.dataset.taskAction);
      feedback('媒体队列状态已更新。');
      if (document.querySelector('#live-status')) await refreshStatus();
    });
    return;
  }

  const idxAct = event.target.closest('[data-rebuild-index]');
  if (idxAct) {
    busy(idxAct, async () => {
      feedback('正在补齐本地向量索引，请稍候…');
      const res = await post('/api/index/rebuild?missing_only=true');
      feedback(`索引补齐完成：处理 ${res.entries} 条收藏，写入 ${res.embedded} 个向量分段。`);
      if (document.querySelector('#live-status')) await refreshStatus();
    });
  }
});

// URL 带 ?t=秒数 时自动定位视频
const initVideo = document.querySelector('video[data-initial-time]');
if (initVideo) {
  seekMedia(initVideo.dataset.sha || '', initVideo.dataset.initialTime, false);
}

// 状态页自动刷新
let refreshing = false;
async function refreshStatus() {
  const container = document.querySelector('#live-status');
  if (!container || refreshing) return;
  refreshing = true;
  try {
    const res = await fetch('/status', { signal: AbortSignal.timeout(10000) });
    if (!res.ok) throw new Error('状态更新失败');
    const next = new DOMParser().parseFromString(await res.text(), 'text/html').querySelector('#live-status');
    if (next) container.replaceWith(next);
  } finally {
    refreshing = false;
  }
}

document.querySelector('#refresh-status')?.addEventListener('click', (e) => busy(e.currentTarget, refreshStatus));
if (document.querySelector('#live-status')) {
  setInterval(() => {
    if (document.hidden || !document.querySelector('#auto-refresh')?.checked) return;
    refreshStatus().catch(() => {});
  }, 15000);
}

// 快速收录弹窗 & 安全 Bookmarklet（仅通过 #capture= hash 预填并立即清空）
const captureDialog = document.querySelector('#capture-dialog');
let captureMode = 'url';

function setCaptureMode(mode) {
  captureMode = mode === 'note' ? 'note' : 'url';
  document.querySelectorAll('.capture-tab').forEach((btn) => {
    const on = btn.dataset.captureMode === captureMode;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-selected', String(on));
  });
  document.querySelectorAll('.capture-pane').forEach((pane) => {
    pane.hidden = pane.dataset.capturePane !== captureMode;
  });
}

function openCaptureDialog(prefillUrl = '', prefillTitle = '') {
  if (!captureDialog) return;
  setCaptureMode('url');
  if (prefillUrl) document.querySelector('#capture-url').value = prefillUrl;
  if (prefillTitle) document.querySelector('#capture-url-title').value = prefillTitle;
  if (typeof captureDialog.showModal === 'function') captureDialog.showModal();
  else captureDialog.setAttribute('open', '');
  const focusTarget = document.querySelector(captureMode === 'url' ? '#capture-url' : '#capture-note-text');
  focusTarget?.focus();
}

function closeCaptureDialog() {
  if (!captureDialog) return;
  if (typeof captureDialog.close === 'function') captureDialog.close();
  else captureDialog.removeAttribute('open');
}

document.querySelector('#open-capture')?.addEventListener('click', () => openCaptureDialog());
document.querySelector('#close-capture')?.addEventListener('click', closeCaptureDialog);
document.querySelector('#cancel-capture')?.addEventListener('click', closeCaptureDialog);
document.querySelectorAll('.capture-tab').forEach((btn) => {
  btn.addEventListener('click', () => setCaptureMode(btn.dataset.captureMode));
});

document.querySelector('#copy-bookmarklet')?.addEventListener('click', async () => {
  const input = document.querySelector('#bookmarklet-code');
  if (!input) return;
  try {
    await navigator.clipboard.writeText(input.value);
    feedback('已复制书签脚本代码。');
  } catch {
    input.select();
    feedback('请按 Ctrl+C 复制选中的书签脚本代码。');
  }
});

document.querySelector('#capture-form')?.addEventListener('submit', async (event) => {
  event.preventDefault();
  const submitBtn = document.querySelector('#submit-capture');
  const privacy = document.querySelector('#capture-private')?.checked ? 'local_only' : 'normal';
  const payload = captureMode === 'note'
    ? {
        mode: 'note',
        title: document.querySelector('#capture-note-title')?.value || '',
        text: document.querySelector('#capture-note-text')?.value || '',
        privacy,
      }
    : {
        mode: 'url',
        url: document.querySelector('#capture-url')?.value || '',
        title: document.querySelector('#capture-url-title')?.value || '',
        note: document.querySelector('#capture-url-note')?.value || '',
        privacy,
      };
  if (captureMode === 'url' && !payload.url.trim()) {
    feedback('请输入要收录的链接。', true);
    return;
  }
  if (captureMode === 'note' && !payload.text.trim()) {
    feedback('笔记正文不能为空。', true);
    return;
  }
  await busy(submitBtn, async () => {
    feedback(captureMode === 'url' ? '正在收录并尝试抓取正文…' : '正在保存笔记…');
    const data = await post('/api/capture', payload);
    closeCaptureDialog();
    location.href = '/collection/' + encodeURIComponent(data.id);
  });
});

// 解析 #capture=...&title=... 预填（零写操作，立即清理地址栏 fragment）
if (location.hash.startsWith('#capture=')) {
  const params = new URLSearchParams(location.hash.slice(1));
  const preUrl = (params.get('capture') || '').slice(0, 2000);
  const preTitle = (params.get('title') || '').slice(0, 180);
  history.replaceState(null, '', location.pathname + location.search);
  if (preUrl) openCaptureDialog(preUrl, preTitle);
}

// 拾藏雷达交互（/discover）
document.querySelector('#run-scout')?.addEventListener('click', (event) => {
  const btn = event.currentTarget;
  busy(btn, async () => {
    feedback('正在从 GitHub 与 Hacker News 巡检新项目，请稍候…');
    const res = await post('/api/scout/run', { use_llm: true, max_items: 8 });
    if (res.skipped) {
      feedback('已有巡检任务在运行，请稍后刷新查看。');
      return;
    }
    feedback(`巡检完成：拉取 ${res.fetched} 条，去重 ${res.deduped} 条，新入箱 ${res.added} 条。`);
    setTimeout(() => location.reload(), 700);
  });
});

document.addEventListener('click', (event) => {
  const saveBtn = event.target.closest('[data-scout-save]');
  if (saveBtn) {
    const id = saveBtn.dataset.scoutSave;
    busy(saveBtn, async () => {
      const res = await post(`/api/scout/items/${encodeURIComponent(id)}/save`);
      const card = document.querySelector(`[data-scout-card="${id}"]`);
      if (card) {
        const btns = card.querySelector('.scout-btns');
        if (btns) {
          btns.textContent = '';
          const link = document.createElement('a');
          link.className = 'btn btn-subtle btn-sm';
          link.href = '/collection/' + encodeURIComponent(res.entry_id);
          link.textContent = '查看笔记 →';
          btns.appendChild(link);
        }
      }
      feedback('已收入拾藏，后台正在抓取正文并整理中文笔记。');
    });
    return;
  }

  const ignoreBtn = event.target.closest('[data-scout-ignore]');
  if (ignoreBtn) {
    const id = ignoreBtn.dataset.scoutIgnore;
    busy(ignoreBtn, async () => {
      await post(`/api/scout/items/${encodeURIComponent(id)}/ignore`);
      document.querySelector(`[data-scout-card="${id}"]`)?.remove();
      feedback('已忽略，后续巡检不会再推荐该条目。');
    });
    return;
  }

  const toggleBtn = event.target.closest('[data-toggle-topic]');
  if (toggleBtn) {
    const id = toggleBtn.dataset.toggleTopic;
    const enabled = toggleBtn.dataset.nextEnabled === 'true';
    busy(toggleBtn, async () => {
      await post(`/api/scout/topics/${encodeURIComponent(id)}/toggle`, { enabled });
      toggleBtn.dataset.nextEnabled = String(!enabled);
      toggleBtn.textContent = enabled ? '已启用' : '已暂停';
      feedback(enabled ? '主题已启用。' : '主题已暂停。');
    });
    return;
  }

  const delBtn = event.target.closest('[data-delete-topic]');
  if (delBtn) {
    const id = delBtn.dataset.deleteTopic;
    busy(delBtn, async () => {
      await post(`/api/scout/topics/${encodeURIComponent(id)}/delete`);
      document.querySelector(`[data-topic-id="${id}"]`)?.remove();
      feedback('已删除关注主题。');
    });
  }
});

document.querySelector('#topic-form')?.addEventListener('submit', async (event) => {
  event.preventDefault();
  const name = document.querySelector('#topic-name')?.value || '';
  const queries = document.querySelector('#topic-queries')?.value || '';
  await busy(event.submitter, async () => {
    await post('/api/scout/topics', { name, queries });
    feedback('关注主题已保存。');
    setTimeout(() => location.reload(), 500);
  });
});
