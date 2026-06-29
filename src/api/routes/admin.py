"""Admin endpoints — tenant management, system stats, and analytics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import HTMLResponse
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import get_current_tenant
from src.api.schemas import TenantCreateRequest, TenantResponse
from src.db.database import get_db
from src.db.models import (
    Conversation as ConversationModel,
)
from src.db.models import (
    KnowledgeDocument,
    Tenant,
)
from src.db.models import (
    Message as MessageModel,
)
from src.db.models import (
    Persona as PersonaModel,
)

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.post("/tenants", response_model=TenantResponse, status_code=status.HTTP_201_CREATED)
async def create_tenant(
    req: TenantCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Create a new tenant (no auth required — this is the onboarding endpoint)."""
    import uuid

    tenant = Tenant(
        name=req.name,
        tenant_id=uuid.uuid4().hex[:12],
        api_key=f"bf_{uuid.uuid4().hex}",
    )
    db.add(tenant)
    await db.flush()

    logger.info(f"Created tenant '{tenant.name}' with key ending ...{tenant.api_key[-8:]}")
    return TenantResponse(
        tenant_id=tenant.tenant_id,
        name=tenant.name,
        api_key=tenant.api_key,
        is_active=tenant.is_active,
        created_at=tenant.created_at,
    )


@router.get("/tenants/me", response_model=TenantResponse)
async def get_my_tenant(
    tenant: Tenant = Depends(get_current_tenant),
):
    """Get current tenant information (requires API key)."""
    return TenantResponse(
        tenant_id=tenant.tenant_id,
        name=tenant.name,
        api_key=tenant.api_key,
        is_active=tenant.is_active,
        created_at=tenant.created_at,
    )


@router.get("/stats")
async def get_stats(
    db: AsyncSession = Depends(get_db),
    tenant: Tenant = Depends(get_current_tenant),
    days: int = Query(default=30, description="Days of history for trend data"),
):
    """Get comprehensive usage stats for the current tenant.

    Returns counts, recent activity, per-persona breakdown, and daily trends.
    """
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=days)

    # ── Aggregate counts ──────────────────────────────────
    persona_count = await db.scalar(
        select(func.count()).select_from(PersonaModel).where(PersonaModel.tenant_id == tenant.id)
    )
    active_persona_count = await db.scalar(
        select(func.count()).select_from(PersonaModel).where(
            PersonaModel.tenant_id == tenant.id, PersonaModel.is_active
        )
    )
    conv_count = await db.scalar(
        select(func.count()).select_from(ConversationModel).where(ConversationModel.tenant_id == tenant.id)
    )

    # ── Message & token stats ─────────────────────────────
    msg_stats = await db.execute(
        select(
            func.count(MessageModel.id),
            func.coalesce(func.sum(MessageModel.tokens_used), 0),
        )
        .select_from(ConversationModel)
        .join(MessageModel, MessageModel.conversation_id == ConversationModel.id)
        .where(ConversationModel.tenant_id == tenant.id)
    )
    total_messages, total_tokens = msg_stats.one()

    # ── Active conversations (recent 7 days) ──────────────
    recent_cutoff = now - timedelta(days=7)
    active_convs = await db.scalar(
        select(func.count(func.distinct(ConversationModel.id)))
        .join(MessageModel, MessageModel.conversation_id == ConversationModel.id)
        .where(
            ConversationModel.tenant_id == tenant.id,
            MessageModel.created_at >= recent_cutoff,
        )
    )

    # ── Recent conversations list (last 10) ───────────────
    recent_convs_result = await db.execute(
        select(ConversationModel, func.count(MessageModel.id).label("msg_count"))
        .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id)
        .where(ConversationModel.tenant_id == tenant.id)
        .group_by(ConversationModel.id)
        .order_by(ConversationModel.updated_at.desc())
        .limit(10)
    )
    recent_convs = []
    for conv, mc in recent_convs_result.all():
        recent_convs.append({
            "conversation_id": conv.conversation_id,
            "title": conv.title,
            "message_count": mc,
            "created_at": conv.created_at.isoformat() if conv.created_at else None,
            "updated_at": conv.updated_at.isoformat() if conv.updated_at else None,
        })

    # ── Per-persona breakdown ─────────────────────────────
    persona_stats_result = await db.execute(
        select(
            PersonaModel.persona_id,
            PersonaModel.name,
            func.count(func.distinct(ConversationModel.id)).label("conv_count"),
            func.count(MessageModel.id).label("msg_count"),
            func.coalesce(func.sum(MessageModel.tokens_used), 0).label("tokens"),
        )
        .outerjoin(ConversationModel, ConversationModel.persona_id == PersonaModel.id)
        .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id)
        .where(PersonaModel.tenant_id == tenant.id)
        .group_by(PersonaModel.id)
        .order_by(func.count(MessageModel.id).desc())
        .limit(20)
    )
    persona_breakdown = []
    for row in persona_stats_result.all():
        persona_breakdown.append({
            "persona_id": row.persona_id,
            "name": row.name,
            "conversation_count": row.conv_count,
            "message_count": row.msg_count,
            "total_tokens": row.tokens,
        })

    # ── Daily trend (conversations + messages per day) ────
    daily_conv = await db.execute(
        select(
            func.date(ConversationModel.created_at).label("day"),
            func.count().label("cnt"),
        )
        .where(
            ConversationModel.tenant_id == tenant.id,
            ConversationModel.created_at >= cutoff,
        )
        .group_by("day")
        .order_by("day")
    )
    _daily_messages = await db.execute(
        select(
            func.date(MessageModel.created_at).label("day"),
            func.count().label("cnt"),
        )
        .where(
            MessageModel.created_at >= cutoff,
        )
        .group_by("day")
        .order_by("day")
    )
    # (We join to filter by tenant — need a different approach)
    daily_msg_tenant = await db.execute(
        select(
            func.date(MessageModel.created_at).label("day"),
            func.count().label("cnt"),
        )
        .join(ConversationModel, MessageModel.conversation_id == ConversationModel.id)
        .where(
            ConversationModel.tenant_id == tenant.id,
            MessageModel.created_at >= cutoff,
        )
        .group_by("day")
        .order_by("day")
    )

    conv_by_day = {row.day: row.cnt for row in daily_conv.all()}
    msg_by_day = {row.day: row.cnt for row in daily_msg_tenant.all()}

    # Fill in all days in range
    daily_trend = []
    cursor = cutoff.date()
    while cursor <= now.date():
        day_str = cursor.isoformat()
        daily_trend.append({
            "date": day_str,
            "conversations": conv_by_day.get(day_str, 0),
            "messages": msg_by_day.get(day_str, 0),
        })
        cursor += timedelta(days=1)

    # ── Knowledge doc count ───────────────────────────────
    knowledge_count = await db.scalar(
        select(func.count()).select_from(KnowledgeDocument).where(
            KnowledgeDocument.tenant_id == tenant.id
        )
    )

    return {
        "tenant_id": tenant.tenant_id,
        "tenant_name": tenant.name,
        "period_days": days,
        # Summary cards
        "summary": {
            "persona_count": persona_count or 0,
            "active_persona_count": active_persona_count or 0,
            "conversation_count": conv_count or 0,
            "active_conversations_7d": active_convs or 0,
            "total_messages": total_messages or 0,
            "total_tokens": total_tokens or 0,
            "knowledge_documents": knowledge_count or 0,
        },
        "persona_breakdown": persona_breakdown,
        "recent_conversations": recent_convs,
        "daily_trend": daily_trend,
    }


# ── Analytics Dashboard HTML ──────────────────────────────
@router.get("/dashboard", response_class=HTMLResponse)
async def analytics_dashboard():
    """Serve a standalone analytics dashboard page."""
    return HTMLResponse(content=ANALYTICS_DASHBOARD_HTML)


ANALYTICS_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Bot Factory — 分析面板</title>
<style>
/* ══════════════════════════════════════════════════════
   Bot Factory Analytics Dashboard
   ══════════════════════════════════════════════════════ */
:root {
  --bg: #f8fafc;
  --surface: #fff;
  --text: #0f172a;
  --text-secondary: #64748b;
  --text-muted: #94a3b8;
  --border: #e2e8f0;
  --primary: #6366f1;
  --primary-light: #eef2ff;
  --green: #22c55e;
  --blue: #3b82f6;
  --orange: #f59e0b;
  --purple: #a855f7;
  --red: #ef4444;
  --radius: 16px;
  --radius-sm: 10px;
  --shadow: 0 1px 3px rgba(0,0,0,.04),0 1px 2px rgba(0,0,0,.06);
  --shadow-md: 0 4px 12px rgba(0,0,0,.06);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b1121; --surface: #111827; --text: #f1f5f9;
    --text-secondary: #94a3b8; --text-muted: #64748b; --border: #1e293b;
    --primary-light: rgba(99,102,241,.12);
  }
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{
  font-family: -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;
  background: var(--bg); color: var(--text); min-height:100vh;
}
/* ── Header ──────────────────────────────── */
header{
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 16px 32px; display:flex; align-items:center; justify-content:space-between;
  box-shadow: var(--shadow);
}
header h1{font-size:20px;font-weight:700;letter-spacing:-.3px}
header .config-area{display:flex;gap:8px;align-items:center}
header input{
  padding: 8px 14px; border: 1px solid var(--border); border-radius: 8px;
  font-size: 13px; background: var(--bg); color: var(--text); outline: none;
  min-width: 240px;
}
header input:focus{border-color:var(--primary);box-shadow:0 0 0 3px var(--primary-light)}
header button{
  padding: 8px 18px; border:none; border-radius: 8px; font-size:13px; font-weight:600;
  cursor:pointer; background:var(--primary); color:#fff; transition:all .2s;
}
header button:hover{opacity:.9;transform:translateY(-1px)}
/* ── Layout ──────────────────────────────── */
.container{max-width:1200px;margin:0 auto;padding:24px 32px}
/* Summary Cards */
.summary-grid{
  display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
  gap:16px; margin-bottom:24px;
}
.card{
  background:var(--surface); border-radius:var(--radius); padding:20px 24px;
  box-shadow:var(--shadow); border:1px solid var(--border);
  transition:all .2s;
}
.card:hover{box-shadow:var(--shadow-md);transform:translateY(-1px)}
.card .card-icon{font-size:28px;margin-bottom:8px}
.card .card-value{font-size:28px;font-weight:700;letter-spacing:-.5px}
.card .card-label{font-size:12px;color:var(--text-secondary);margin-top:4px}
.card .card-sub{font-size:11px;color:var(--text-muted);margin-top:2px}
/* Sections */
.section{
  background:var(--surface); border-radius:var(--radius); padding:24px;
  box-shadow:var(--shadow); border:1px solid var(--border); margin-bottom:20px;
}
.section h3{font-size:16px;font-weight:650;margin-bottom:16px;letter-spacing:-.2px}
/* Table */
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;padding:10px 12px;color:var(--text-muted);font-weight:500;border-bottom:2px solid var(--border);font-size:11px;text-transform:uppercase;letter-spacing:.5px}
td{padding:10px 12px;border-bottom:1px solid var(--border);color:var(--text-secondary)}
tr:last-child td{border-bottom:none}
tr:hover td{background:var(--bg)}
/* Chart bars */
.chart-bar-row{display:flex;align-items:center;gap:10px;margin-bottom:6px}
.chart-bar-label{min-width:90px;font-size:12px;color:var(--text-secondary);text-align:right}
.chart-bar-track{flex:1;height:8px;background:var(--border);border-radius:4px;overflow:hidden}
.chart-bar-fill{height:100%;border-radius:4px;transition:width .5s cubic-bezier(.4,0,.2,1)}
.chart-bar-value{min-width:40px;font-size:11px;color:var(--text-muted);text-align:left}
/* Trend chart */
.trend-chart{display:flex;align-items:flex-end;gap:3px;height:160px;padding:8px 0}
.trend-bar{flex:1;border-radius:4px 4px 0 0;transition:height .4s;position:relative;cursor:pointer;min-width:8px}
.trend-bar:hover{opacity:.75}
.trend-bar .tooltip{display:none;position:absolute;bottom:100%;left:50%;transform:translateX(-50%);background:var(--text);color:var(--surface);padding:4px 10px;border-radius:6px;font-size:11px;white-space:nowrap;pointer-events:none}
.trend-bar:hover .tooltip{display:block}
/* Legend */
.legend{display:flex;gap:20px;margin-bottom:12px;font-size:12px;color:var(--text-secondary)}
.legend span{display:flex;align-items:center;gap:6px}
.legend-dot{width:10px;height:10px;border-radius:3px}
/* Responsive */
@media (max-width:768px){
  header{flex-direction:column;gap:12px;padding:12px 16px}
  header .config-area{flex-wrap:wrap}
  header input{min-width:180px}
  .container{padding:16px}
  .summary-grid{grid-template-columns:repeat(2,1fr)}
}
/* Loading */
.loading{text-align:center;padding:40px;color:var(--text-muted)}
.error{text-align:center;padding:20px;color:var(--red)}
</style>
</head>
<body>

<header>
  <h1>📊 Bot Factory 分析面板</h1>
  <div class="config-area">
    <input id="apiUrl" placeholder="API 地址 (http://localhost:8000/api/v1)" value="">
    <input id="apiKey" type="password" placeholder="API Key (bf_xxx)" value="">
    <button onclick="loadStats()">加载数据</button>
  </div>
</header>

<div class="container" id="app">
  <div class="loading">👆 请先填写 API 地址和 Key，然后点击"加载数据"</div>
</div>

<script>
const $ = id => document.getElementById(id);

// ── Load from localStorage ──────────────────
function init() {
  try {
    const s = JSON.parse(localStorage.getItem('bf_admin_config'));
    if (s) {
      $('apiUrl').value = s.apiUrl || '';
      $('apiKey').value = s.apiKey || '';
    }
  } catch(e) {}
  // Auto-load if config present
  if ($('apiUrl').value && $('apiKey').value) loadStats();
}
init();

async function loadStats() {
  const apiUrl = $('apiUrl').value.trim().replace(/\/+$/, '');
  const apiKey = $('apiKey').value.trim();
  if (!apiUrl || !apiKey) { alert('请填写 API 地址和 Key'); return; }

  localStorage.setItem('bf_admin_config', JSON.stringify({apiUrl, apiKey}));

  const app = $('app');
  app.innerHTML = '<div class="loading">⏳ 加载中...</div>';

  try {
    const resp = await fetch(`${apiUrl}/admin/stats?days=30`, {
      headers: { 'X-API-Key': apiKey }
    });
    if (!resp.ok) {
      const err = await resp.json().catch(()=>({detail:resp.statusText}));
      throw new Error(err.detail || '请求失败');
    }
    const data = await resp.json();
    render(data);
  } catch(e) {
    $('app').innerHTML = `<div class="error">❌ 加载失败: ${e.message}</div>`;
  }
}

function render(d) {
  const s = d.summary;
  const app = $('app');

  // ── Summary Cards ──────────────────────────
  const cards = [
    { icon:'🤖', value:s.persona_count, label:'Persona 总数', sub:`${s.active_persona_count} 活跃`, color:'' },
    { icon:'💬', value:s.conversation_count, label:'会话总数', sub:`${s.active_conversations_7d} 近7天活跃`, color:'' },
    { icon:'📝', value:s.total_messages, label:'消息总数', color:'' },
    { icon:'⚡', value:fmtNum(s.total_tokens), label:'Token 消耗', sub:`约 ¥${(s.total_tokens/1e6*15).toFixed(2)}`, color:'' },
    { icon:'📚', value:s.knowledge_documents, label:'知识文档', color:'' },
  ];

  let html = '<div class="summary-grid">';
  for (const c of cards) {
    html += `<div class="card">
      <div class="card-icon">${c.icon}</div>
      <div class="card-value">${c.value.toLocaleString()}</div>
      <div class="card-label">${c.label}</div>
      ${c.sub ? `<div class="card-sub">${c.sub}</div>` : ''}
    </div>`;
  }
  html += '</div>';

  // ── Daily Trend Chart ──────────────────────
  if (d.daily_trend && d.daily_trend.length > 0) {
    const maxMsg = Math.max(...d.daily_trend.map(x=>x.messages), 1);
    const maxConv = Math.max(...d.daily_trend.map(x=>x.conversations), 1);
    html += '<div class="section"><h3>📈 30天趋势</h3>';
    html += '<div class="legend"><span><span class="legend-dot" style="background:var(--primary)"></span>消息数</span><span><span class="legend-dot" style="background:var(--blue)"></span>新会话</span></div>';
    html += '<div class="trend-chart">';
    for (const day of d.daily_trend) {
      const msgH = (day.messages / maxMsg * 140) || 2;
      const convH = (day.conversations / maxConv * 140) || 2;
      html += `<div style="flex:1;display:flex;flex-direction:column;justify-content:flex-end;gap:2px;align-items:center">
        <div class="trend-bar" style="height:${msgH}px;background:var(--primary);width:100%">
          <div class="tooltip">${day.date}<br>${day.messages} 消息</div>
        </div>
        <div class="trend-bar" style="height:${convH}px;background:var(--blue);width:100%">
          <div class="tooltip">${day.date}<br>${day.conversations} 新会话</div>
        </div>
      </div>`;
    }
    html += '</div></div>';
  }

  // ── Persona Breakdown ──────────────────────
  if (d.persona_breakdown && d.persona_breakdown.length > 0) {
    html += '<div class="section"><h3>🏷️ Persona 使用排行</h3>';
    html += '<table><thead><tr><th>名称</th><th>ID</th><th>会话</th><th>消息</th><th>Tokens</th></tr></thead><tbody>';
    for (const p of d.persona_breakdown) {
      html += `<tr>
        <td style="font-weight:500;color:var(--text)">${esc(p.name)}</td>
        <td style="font-family:monospace;font-size:11px">${esc(p.persona_id)}</td>
        <td>${p.conversation_count}</td>
        <td>${p.message_count}</td>
        <td>${fmtNum(p.total_tokens)}</td>
      </tr>`;
    }
    html += '</tbody></table></div>';
  }

  // ── Recent Conversations ───────────────────
  if (d.recent_conversations && d.recent_conversations.length > 0) {
    html += '<div class="section"><h3>🕐 最近会话</h3>';
    html += '<table><thead><tr><th>标题</th><th>ID</th><th>消息数</th><th>更新时间</th></tr></thead><tbody>';
    for (const c of d.recent_conversations) {
      html += `<tr>
        <td style="font-weight:500;color:var(--text)">${esc(c.title || '未命名')}</td>
        <td style="font-family:monospace;font-size:11px">${esc(c.conversation_id)}</td>
        <td>${c.message_count}</td>
        <td>${fmtTime(c.updated_at)}</td>
      </tr>`;
    }
    html += '</tbody></table></div>';
  }

  // Tenant info
  html += `<div class="section" style="font-size:12px;color:var(--text-muted);text-align:center">
    租户: ${esc(d.tenant_name || d.tenant_id)} · 数据周期: ${d.period_days} 天 · 刷新时间: ${new Date().toLocaleString()}
  </div>`;

  app.innerHTML = html;
}

function fmtNum(n) {
  if (n == null) return '0';
  if (n >= 1e6) return (n/1e6).toFixed(1)+'M';
  if (n >= 1e3) return (n/1e3).toFixed(1)+'K';
  return String(n);
}
function fmtTime(s) {
  if (!s) return '-';
  const d = new Date(s);
  const now = new Date();
  const diff = now - d;
  if (diff < 6e4) return '刚刚';
  if (diff < 36e5) return Math.floor(diff/6e4)+'分钟前';
  if (diff < 864e5) return Math.floor(diff/36e5)+'小时前';
  if (diff < 1728e5) return '昨天';
  return d.toLocaleDateString('zh-CN');
}
function esc(s) { const d=document.createElement('div');d.textContent=s;return d.innerHTML; }
</script>
</body>
</html>"""
