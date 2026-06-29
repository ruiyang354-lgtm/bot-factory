/**
 * Bot Factory — Embeddable AI Chat Widget
 * v0.1.0 — Drop one <script> tag, get an AI chatbot on your site.
 *
 * Usage:
 *   <script src="http://localhost:8000/api/v1/widget/embed"
 *           data-persona-id="p_xxx"
 *           data-api-key="bf_xxx"
 *           data-api-url="http://localhost:8000/api/v1">
 *   </script>
 *
 * Optional data attributes:
 *   data-title      — Chat panel title (default: "在线客服")
 *   data-subtitle   — Subtitle text (default: "AI 客服助手")
 *   data-theme      — Primary color hex (default: "#DB2777")
 *   data-avatar     — Avatar emoji (default: "🌸")
 *   data-position   — "bottom-right" | "bottom-left" (default: "bottom-right")
 *   data-welcome    — Welcome message (default: "你好！有什么可以帮你的吗？")
 */

(function () {
  'use strict';

  var script = document.currentScript;
  if (!script) return;

  // ── Config from data attributes ──────────────────────
  var config = {
    apiUrl: script.getAttribute('data-api-url') || 'http://localhost:8000/api/v1',
    apiKey: script.getAttribute('data-api-key') || '',
    personaId: script.getAttribute('data-persona-id') || '',
    title: script.getAttribute('data-title') || '在线客服',
    subtitle: script.getAttribute('data-subtitle') || 'AI 客服助手',
    theme: script.getAttribute('data-theme') || '#DB2777',
    avatar: script.getAttribute('data-avatar') || '🌸',
    position: script.getAttribute('data-position') || 'bottom-right',
    welcome: script.getAttribute('data-welcome') || '你好！有什么可以帮你的吗？',
  };

  if (!config.personaId) {
    console.warn('[BotFactory] data-persona-id is required. Widget not loaded.');
    return;
  }

  // ── Inject styles ────────────────────────────────────
  var css = [
    '#bf-widget-container { position:fixed; z-index:99999; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }',
    '#bf-widget-container.bottom-right { bottom:20px; right:20px; }',
    '#bf-widget-container.bottom-left { bottom:20px; left:20px; }',
    '#bf-widget-btn { width:56px; height:56px; border-radius:50%; border:none; cursor:pointer; ',
    '  box-shadow:0 4px 20px rgba(0,0,0,0.18); display:flex; align-items:center; justify-content:center; ',
    '  font-size:26px; transition:transform 0.2s,box-shadow 0.2s; position:relative; }',
    '#bf-widget-btn:hover { transform:scale(1.08); box-shadow:0 6px 28px rgba(0,0,0,0.25); }',
    '#bf-widget-btn:active { transform:scale(0.96); }',
    '#bf-widget-badge { position:absolute; top:-2px; right:-2px; width:12px; height:12px; ',
    '  border-radius:50%; background:#22c55e; border:2px solid #fff; }',
    '#bf-widget-panel { position:fixed; bottom:90px; width:380px; max-width:calc(100vw-32px); ',
    '  height:560px; max-height:calc(100vh-120px); border-radius:16px; overflow:hidden; ',
    '  box-shadow:0 8px 40px rgba(0,0,0,0.18); display:none; flex-direction:column; ',
    '  background:#fff; transition:opacity 0.25s,transform 0.25s; }',
    '#bf-widget-panel.open { display:flex; }',
    '#bf-widget-panel.bottom-right { right:0; }',
    '#bf-widget-panel.bottom-left { left:0; }',
    '#bf-widget-panel iframe { flex:1; border:none; width:100%; height:100%; }',
    '#bf-widget-close { position:absolute; top:10px; right:12px; z-index:10; ',
    '  width:28px; height:28px; border-radius:50%; border:none; background:rgba(0,0,0,0.35); ',
    '  color:#fff; font-size:16px; cursor:pointer; display:flex; align-items:center; justify-content:center; }',
    '#bf-widget-close:hover { background:rgba(0,0,0,0.55); }',
    '@media (max-width:480px) { #bf-widget-panel { width:100vw; height:100vh; max-height:100vh; ',
    '  bottom:0; border-radius:0; } #bf-widget-panel.bottom-right { right:0; } #bf-widget-panel.bottom-left { left:0; } }',
  ].join('\n');

  var styleEl = document.createElement('style');
  styleEl.textContent = css;
  document.head.appendChild(styleEl);

  // ── Build DOM ─────────────────────────────────────────
  var container = document.createElement('div');
  container.id = 'bf-widget-container';
  container.className = config.position;
  document.body.appendChild(container);

  // Chat button
  var btn = document.createElement('button');
  btn.id = 'bf-widget-btn';
  btn.title = config.title;
  btn.style.background = config.theme;
  btn.style.color = '#fff';
  btn.innerHTML = '<span>' + config.avatar + '</span><span id="bf-widget-badge"></span>';
  container.appendChild(btn);

  // Chat panel (iframe)
  var panel = document.createElement('div');
  panel.id = 'bf-widget-panel';
  panel.className = config.position;

  // Close button (inside panel)
  var closeBtn = document.createElement('button');
  closeBtn.id = 'bf-widget-close';
  closeBtn.innerHTML = '✕';
  closeBtn.onclick = function () { panel.classList.remove('open'); };
  panel.appendChild(closeBtn);

  // Build iframe URL with config
  var iframeSrc = config.apiUrl + '/widget/chat' +
    '?api_url=' + encodeURIComponent(config.apiUrl) +
    '&api_key=' + encodeURIComponent(config.apiKey) +
    '&persona_id=' + encodeURIComponent(config.personaId) +
    '&theme=' + encodeURIComponent(config.theme) +
    '&embedded=1';

  var iframe = document.createElement('iframe');
  iframe.src = iframeSrc;
  iframe.title = config.title;
  iframe.allow = 'clipboard-write';
  panel.appendChild(iframe);

  container.appendChild(panel);

  // ── Toggle logic ──────────────────────────────────────
  var isOpen = false;
  btn.onclick = function () {
    isOpen = !isOpen;
    if (isOpen) {
      panel.classList.add('open');
      btn.style.transform = 'scale(0.9)';
    } else {
      panel.classList.remove('open');
      btn.style.transform = '';
    }
  };

  // ── API: open/close from parent page ─────────────────
  window.BotFactory = {
    open: function () { panel.classList.add('open'); isOpen = true; btn.style.transform = 'scale(0.9)'; },
    close: function () { panel.classList.remove('open'); isOpen = false; btn.style.transform = ''; },
    toggle: function () { btn.onclick(); },
    config: config,
  };

  console.log('[BotFactory] Widget ready — persona:', config.personaId);
})();
