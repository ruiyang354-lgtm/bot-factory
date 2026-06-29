# 🚀 Bot Factory — 部署指南

本指南面向**客户和开发者**，覆盖从零开始部署 Bot Factory 的完整流程。

---

## 一、前置条件

| 依赖 | 版本要求 | 用途 |
|------|---------|------|
| Python | 3.11+ | 运行环境 |
| Docker（可选） | 20.10+ | PostgreSQL + pgvector 容器 |
| LLM API Key | — | 至少配一个：DeepSeek / Claude / Qwen / OpenAI |

**不需要 GPU**。Embedding 模型使用 CPU 运行（sentence-transformers），约 80MB 内存。

---

## 二、快速启动（本地开发 / Demo）

### 1. 安装依赖

```bash
cd bot-factory
pip install -e "."
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，至少填一个 LLM API Key：

```ini
# 推荐：DeepSeek（国内友好，便宜）
DEEPSEEK_API_KEY=sk-your-key-here
DEFAULT_LLM=deepseek
DEFAULT_MODEL=deepseek-chat

# 或者：Claude（效果最好）
# ANTHROPIC_API_KEY=sk-ant-your-key
# DEFAULT_LLM=claude
# DEFAULT_MODEL=claude-sonnet-4-6
```

### 3. 一键 Demo 启动

```bash
python scripts/demo.py
```

这会自动完成：
- ✅ 创建 SQLite 数据库
- ✅ 导入小C（电商客服）Demo Persona
- ✅ 预置 5 条示例对话
- ✅ 启动 API 服务器

然后浏览器自动打开 Demo 页面。如果不自动打开，手动访问：

| 地址 | 说明 |
|------|------|
| http://localhost:8000/demo | 品牌 Demo 展示页 |
| http://localhost:8000/docs | Swagger API 文档 |
| http://localhost:8000/api/v1/widget/chat | 聊天组件 |

### 4. Demo 凭据

```
API Key:  bf_demo_ecommerce_c_2024
Persona:  demo_ecommerce_c (小C)
```

---

## 三、生产部署（Docker）

### 1. 启动 PostgreSQL + pgvector

```bash
docker compose up -d db
```

### 2. 修改 .env

```ini
DATABASE_URL=postgresql+asyncpg://botfactory:botfactory@localhost:5432/botfactory
DEBUG=false
```

### 3. 运行数据库迁移

```bash
alembic upgrade head
```

### 4. 启动服务

```bash
# 直接运行
python -m src.main

# 或使用 Docker
docker compose up -d api
```

### 5. 创建租户和 Persona

```bash
# 创建租户（获取 API Key）
curl -X POST http://localhost:8000/api/v1/admin/tenants \
  -H "Content-Type: application/json" \
  -d '{"name": "我的品牌"}'

# 返回的 api_key 请妥善保存

# 创建 AI 客服 Persona
curl -X POST http://localhost:8000/api/v1/personas \
  -H "Content-Type: application/json" \
  -H "X-API-Key: bf_YOUR_KEY" \
  -d '{
    "name": "品牌客服",
    "basic_info": "品牌客服，3年经验",
    "personality_profile": "专业亲切，善于解决问题",
    "labels": {"industry": "电商", "tone": "温暖专业"}
  }'
```

---

## 四、LLM 提供商配置

Bot Factory 支持 4 种 LLM，按性价比推荐排序：

| 提供商 | 价格 | 效果 | 国内访问 | 推荐场景 |
|--------|------|------|---------|---------|
| DeepSeek | ¥2/百万tokens | ⭐⭐⭐⭐ | ✅ 直连 | **日常使用** |
| Qwen (通义千问) | ¥2/百万tokens | ⭐⭐⭐⭐ | ✅ 直连 | 合规要求 |
| Claude | $3/百万tokens | ⭐⭐⭐⭐⭐ | 需代理 | 高质量需求 |
| OpenAI | $2.5/百万tokens | ⭐⭐⭐⭐⭐ | 需代理 | 国际客户 |

配置示例（`.env`）：

```ini
# DeepSeek
DEEPSEEK_API_KEY=sk-xxx
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEFAULT_LLM=deepseek
DEFAULT_MODEL=deepseek-chat

# Qwen / 通义千问
DASHSCOPE_API_KEY=sk-xxx
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DEFAULT_LLM=qwen
DEFAULT_MODEL=qwen-plus

# Claude (Anthropic)
ANTHROPIC_API_KEY=sk-ant-xxx
# ANTHROPIC_BASE_URL=https://api.anthropic.com  # 默认，如需代理可改
DEFAULT_LLM=claude
DEFAULT_MODEL=claude-sonnet-4-6
```

---

## 五、渠道部署

### 网页 Widget

在任意网站 `<head>` 中嵌入一行代码：

```html
<script src="http://your-server:8000/api/v1/widget/embed"
        data-persona-id="p_YOUR_PERSONA_ID"
        data-api-key="bf_YOUR_KEY"
        data-api-url="http://your-server:8000/api/v1"
        data-title="在线客服"
        data-avatar="🌸"
        data-theme="#f59e0b">
</script>
```

可选属性：

| 属性 | 说明 | 默认值 |
|------|------|--------|
| `data-title` | 聊天面板标题 | 在线客服 |
| `data-subtitle` | 副标题 | AI 客服助手 |
| `data-theme` | 主题色（hex） | #DB2777 |
| `data-avatar` | 头像 emoji | 🌸 |
| `data-position` | 位置：bottom-right / bottom-left | bottom-right |
| `data-welcome` | 欢迎语 | 你好！ |

### 微信公众号

在 `.env` 中配置：

```ini
WECHAT_MP_TOKEN=your_token
WECHAT_MP_TENANT_ID=your_tenant_id
```

然后在微信公众平台后台配置服务器 URL：
```
https://your-server/api/v1/channels/wechat-mp
```

### 飞书

```ini
FEISHU_APP_ID=your_app_id
FEISHU_APP_SECRET=your_app_secret
FEISHU_TENANT_ID=your_tenant_id
```

在飞书开放平台配置事件订阅：
```
https://your-server/api/v1/channels/feishu
```

---

## 六、常见问题排查

### Q: 启动报错 "No module named 'anthropic'"
A: `pip install -e "."` 没有安装完整。检查 pyproject.toml 依赖，或手动 `pip install anthropic`

### Q: 对话回复说 "AI 暂时不可用"
A: 检查 `.env` 中的 API Key 是否正确，LLM 提供商是否可访问

### Q: 如何切换 LLM？
A: 修改 `.env` 中的 `DEFAULT_LLM` 和 `DEFAULT_MODEL`，重启服务

### Q: 数据库在哪？
A: SQLite 模式下在 `data/bot_factory.db`。PostgreSQL 模式下在 Docker 容器中

### Q: 如何备份数据？
A: SQLite: 直接复制 `data/bot_factory.db`。PostgreSQL: `docker compose exec db pg_dump`

### Q: 如何添加更多 Persona？
A: 通过 API: `POST /api/v1/personas`，或直接编辑 `exes/` 目录下的文件

---

## 七、运行测试

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
ruff check src/
```

---

## 八、定价参考

| 服务类型 | 价格范围 | 包含 |
|---------|---------|------|
| 基础部署 | ¥5,000-8,000 | 1个Persona + 网页Widget + 基础配置 |
| 标准服务 | ¥8,000-15,000 | 以上 + 微信公众号/飞书 + 知识库搭建 + 1个月维护 |
| 定制服务 | ¥15,000-30,000 | 以上 + 多渠道 + 专属API + 培训 + 3个月维护 |
| 持续维护 | ¥2,000/月 | Bug修复、Persona优化、知识库更新 |

---

## 九、项目结构速查

```
bot-factory/
├── src/main.py               ← API 入口
├── src/api/routes/           ← REST API 路由
├── src/bot/                  ← Bot 运行时引擎
├── src/llm/                  ← LLM 路由 & 分析
├── src/parsers/              ← 聊天记录/社交媒体解析
├── src/prompts/              ← LLM 提示模板
├── exes/ecommerce_assistant/ ← 小C Demo Persona
├── scripts/demo.py           ← 一键 Demo 启动
├── tests/                    ← 测试
├── DEPLOY.md                 ← 本文件
└── .env.example              ← 环境变量模板
```
