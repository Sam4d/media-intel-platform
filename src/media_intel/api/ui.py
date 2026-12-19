from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(include_in_schema=False)

UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"


@router.get("/", response_class=HTMLResponse)
async def analyst_workbench() -> HTMLResponse:
    return HTMLResponse(content=UI_INDEX_PATH.read_text(encoding="utf-8"))
