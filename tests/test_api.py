"""FastAPI backend endpoint tests: health, mermaid, HITL pause/resume, and 3-Tier Memory API."""

from fastapi.testclient import TestClient

from scout.api.app import create_app
from scout.config import Settings
from scout.service import ScoutService
from tests.test_graph_flow import FakeLLMRouter, _make_fake_postings, _make_mock_tool


def test_fastapi_hitl_and_memory_endpoints(tmp_path):
    mock_tool, _ = _make_mock_tool(_make_fake_postings(20, role="Software Engineer", location="Austin, TX", currency="USD"))
    settings = Settings(_env_file=None, data_dir=tmp_path, batch_size=20)
    router = FakeLLMRouter(ambiguous=True, role="Engineer", location="Texas", currency="USD")
    svc = ScoutService(settings=settings, llm_router=router, tools=[mock_tool], use_memory_backends=False)
    client = TestClient(create_app(service=svc))

    # Health & Mermaid diagram
    assert client.get("/api/health").status_code == 200
    mermaid_resp = client.get("/api/graph/mermaid")
    assert mermaid_resp.status_code == 200
    assert "clarify_with_user" in mermaid_resp.text
    assert "analyze_batch" in mermaid_resp.text

    # Start ambiguous run -> Pause #1
    r1 = client.post("/api/runs", json={"request": "Engineer, Texas", "user_id": "api_user", "require_plan_approval": True})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "paused"
    assert d1["interrupt"]["pause_type"] == "clarification"
    tid = d1["thread_id"]

    # Resume Pause #1 -> Pause #2 (plan_approval)
    r2 = client.post(f"/api/runs/{tid}/resume", json={"resume": {"answers": {"role_specialization": "Software Engineer", "city_scope": "Austin, TX"}}})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "paused"
    assert d2["interrupt"]["pause_type"] == "plan_approval"

    # Resume Pause #2 -> Completed Brief
    r3 = client.post(f"/api/runs/{tid}/resume", json={"resume": {"approved": True}})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["status"] == "completed"
    assert d3["market_brief"]["metrics"]["relevant_count"] == 20

    # Memory CRUD API
    mem_r = client.get("/api/memory/api_user")
    assert mem_r.status_code == 200
    assert len(mem_r.json()["tier2_episodic_runs"]) == 1

    put_r = client.put("/api/memory/api_user/preferences", json={"preferred_currency": "GBP"})
    assert put_r.status_code == 200
    assert put_r.json()["preferences"]["preferred_currency"] == "GBP"

    del_r = client.delete("/api/memory/api_user")
    assert del_r.status_code == 200
    assert client.get("/api/memory/api_user").json()["tier2_episodic_runs"] == []
