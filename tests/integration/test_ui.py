import httpx

from media_intel.api.app import app


async def test_analyst_workbench_ui_serves_all_four_panels() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        html = resp.text
        assert "Media Intel Platform" in html
        assert "/articles/hybrid-search" in html
        assert "/intelligence/inbrief" in html
        assert "/sentinel/alerts" in html
        assert "/entities" in html
