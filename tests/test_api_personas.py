"""Tests for Persona CRUD API endpoints."""

import pytest
from unittest.mock import patch, AsyncMock

from src.llm.router import LLMResponse, LLMProvider


# ── Helpers ────────────────────────────────────────

def _mock_llm_response(text="mock analysis"):
    return LLMResponse(text=text, provider=LLMProvider.CLAUDE, model="claude-test")


def _mock_builder_result():
    """Return a mock result matching PersonaBuilder.build() return type."""
    from types import SimpleNamespace
    return SimpleNamespace(
        persona_md="# 小美\n\n性格温柔。",
        memories_md="用户喜欢咖啡。",
        meta_json={"confidence_level": "high", "labels": {}},
    )


# ── Tests ──────────────────────────────────────────

class TestCreatePersona:
    """POST /api/v1/personas"""

    @pytest.mark.asyncio
    async def test_create_basic_persona(self, test_client):
        """Create persona with minimal info — mocks LLM pipeline."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis text"
            mock_build.return_value = _mock_builder_result()

            resp = await client.post("/api/v1/personas", json={
                "name": "小美",
                "basic_info": "24岁，上海人",
                "personality_profile": "温柔细心",
            })

            assert resp.status_code == 201
            data = resp.json()
            assert data["name"] == "小美"
            assert data["persona_id"].startswith("p_")
            assert "温柔" in data["persona_md"]
            assert data["is_active"] is True
            assert data["version"] == 1

    @pytest.mark.asyncio
    async def test_create_persona_with_labels(self, test_client):
        """Create with personality labels."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            resp = await client.post("/api/v1/personas", json={
                "name": "阿强",
                "basic_info": "30岁，北京人",
                "personality_profile": "开朗幽默",
                "labels": {"attachment_style": "secure", "MBTI": "ENFP"},
            })

            assert resp.status_code == 201
            data = resp.json()
            assert data["name"] == "阿强"

    @pytest.mark.asyncio
    async def test_create_persona_fallback_on_llm_failure(self, test_client):
        """When LLM fails, persona still gets created with fallback."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.side_effect = Exception("LLM timeout")

            resp = await client.post("/api/v1/personas", json={
                "name": "fallback-bot",
                "basic_info": "test",
                "personality_profile": "test",
            })

            assert resp.status_code == 201
            data = resp.json()
            assert data["name"] == "fallback-bot"
            assert "LLM" in data["persona_md"] or "失败" in data["persona_md"]


class TestListPersonas:
    """GET /api/v1/personas"""

    @pytest.mark.asyncio
    async def test_list_empty(self, test_client):
        """List personas when none exist."""
        client, tenant = test_client
        resp = await client.get("/api/v1/personas")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_list_with_personas(self, test_client, db_session):
        """List after creating personas."""
        client, tenant = test_client

        # Create 2 personas via API
        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            await client.post("/api/v1/personas", json={
                "name": "Bot-A", "basic_info": "a", "personality_profile": "a"
            })
            await client.post("/api/v1/personas", json={
                "name": "Bot-B", "basic_info": "b", "personality_profile": "b"
            })

        resp = await client.get("/api/v1/personas")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert len(data["items"]) == 2
        names = [p["name"] for p in data["items"]]
        assert "Bot-A" in names
        assert "Bot-B" in names

    @pytest.mark.asyncio
    async def test_list_respects_limit(self, test_client):
        """List with limit parameter."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            for i in range(5):
                await client.post("/api/v1/personas", json={
                    "name": f"Bot-{i}", "basic_info": "x", "personality_profile": "x"
                })

        resp = await client.get("/api/v1/personas?limit=2")
        data = resp.json()
        assert data["total"] == 5
        assert len(data["items"]) == 2


class TestGetPersona:
    """GET /api/v1/personas/{id}"""

    @pytest.mark.asyncio
    async def test_get_existing(self, test_client):
        """Get a specific persona."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            create_resp = await client.post("/api/v1/personas", json={
                "name": "查找测试", "basic_info": "x", "personality_profile": "x"
            })
            pid = create_resp.json()["persona_id"]

        resp = await client.get(f"/api/v1/personas/{pid}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["persona_id"] == pid
        assert data["name"] == "查找测试"

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, test_client):
        """Get a persona that doesn't exist."""
        client, tenant = test_client
        resp = await client.get("/api/v1/personas/p_nonexistent")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_other_tenant_persona_not_visible(self, test_client, db_session):
        """A tenant cannot see another tenant's persona."""
        client, tenant = test_client

        # Create persona for this tenant
        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()
            create_resp = await client.post("/api/v1/personas", json={
                "name": "我的", "basic_info": "x", "personality_profile": "x"
            })
            pid = create_resp.json()["persona_id"]

        # Other tenant
        from src.db.models import Tenant
        import uuid
        other = Tenant(
            tenant_id=f"other_{uuid.uuid4().hex[:8]}",
            name="Other", api_key=f"bf_other_{uuid.uuid4().hex[:12]}", is_active=True,
        )
        db_session.add(other)
        await db_session.commit()

        # Override auth to use other tenant
        async def override_other():
            return other
        from src.api.dependencies import get_current_tenant
        from src.main import app

        old_override = app.dependency_overrides.get(get_current_tenant)
        app.dependency_overrides[get_current_tenant] = override_other

        resp = await client.get(f"/api/v1/personas/{pid}")
        # Should be 404 because the persona belongs to the original tenant
        assert resp.status_code == 404

        # Restore
        if old_override:
            app.dependency_overrides[get_current_tenant] = old_override
        else:
            del app.dependency_overrides[get_current_tenant]


class TestUpdatePersona:
    """PUT /api/v1/personas/{id}"""

    @pytest.mark.asyncio
    async def test_apply_corrections(self, test_client):
        """Apply corrections to a persona."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            create_resp = await client.post("/api/v1/personas", json={
                "name": "进化测试", "basic_info": "x", "personality_profile": "x"
            })
            pid = create_resp.json()["persona_id"]

        with patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            resp = await client.put(f"/api/v1/personas/{pid}", json={
                "corrections": [
                    {"scene": "用户说难过", "wrong": "别难过", "correct": "我在呢"},
                    {"scene": "用户很生气", "wrong": "冷静一下", "correct": "我理解你的愤怒"},
                ]
            })

        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == 2  # Incremented

        # Verify corrections stored
        corr_resp = await client.get(f"/api/v1/personas/{pid}/corrections")
        assert corr_resp.status_code == 200
        corrections = corr_resp.json()
        assert len(corrections) == 2

    @pytest.mark.asyncio
    async def test_update_nonexistent(self, test_client):
        """Update a persona that doesn't exist."""
        client, tenant = test_client
        resp = await client.put("/api/v1/personas/p_nonexistent", json={
            "corrections": [{"scene": "test", "wrong": "wrong", "correct": "correct"}]
        })
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_apply_empty_corrections(self, test_client):
        """Update with no corrections — should still bump version."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            create_resp = await client.post("/api/v1/personas", json={
                "name": "空更新", "basic_info": "x", "personality_profile": "x"
            })
            pid = create_resp.json()["persona_id"]

        with patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            resp = await client.put(f"/api/v1/personas/{pid}", json={
                "corrections": []
            })

        assert resp.status_code == 200
        assert resp.json()["version"] == 2


class TestDeletePersona:
    """DELETE /api/v1/personas/{id}"""

    @pytest.mark.asyncio
    async def test_delete_existing(self, test_client):
        """Delete a persona."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            create_resp = await client.post("/api/v1/personas", json={
                "name": "待删除", "basic_info": "x", "personality_profile": "x"
            })
            pid = create_resp.json()["persona_id"]

        resp = await client.delete(f"/api/v1/personas/{pid}")
        assert resp.status_code == 204

        # Verify gone
        get_resp = await client.get(f"/api/v1/personas/{pid}")
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, test_client):
        """Delete a persona that doesn't exist."""
        client, tenant = test_client
        resp = await client.delete("/api/v1/personas/p_nonexistent")
        assert resp.status_code == 404


class TestCorrections:
    """GET /api/v1/personas/{id}/corrections"""

    @pytest.mark.asyncio
    async def test_no_corrections(self, test_client):
        """List corrections for persona with none."""
        client, tenant = test_client

        with patch("src.api.routes.personas.PersonaAnalyzer.analyze", new_callable=AsyncMock) as mock_analyze, \
             patch("src.api.routes.personas.PersonaBuilder.build", new_callable=AsyncMock) as mock_build, \
             patch("src.api.routes.personas.save_persona_to_disk", new_callable=AsyncMock):
            mock_analyze.return_value = "analysis"
            mock_build.return_value = _mock_builder_result()

            create_resp = await client.post("/api/v1/personas", json={
                "name": "无纠正", "basic_info": "x", "personality_profile": "x"
            })
            pid = create_resp.json()["persona_id"]

        resp = await client.get(f"/api/v1/personas/{pid}/corrections")
        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_corrections_for_nonexistent_persona(self, test_client):
        """Corrections for nonexistent persona returns empty."""
        client, tenant = test_client
        resp = await client.get("/api/v1/personas/p_nonexistent/corrections")
        assert resp.status_code == 200
        assert resp.json() == []
