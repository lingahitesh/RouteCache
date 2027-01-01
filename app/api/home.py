"""Public usage page. Rendering it never calls a model or reads request logs."""
from pathlib import Path
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return HTMLResponse(Path(__file__).with_name("home.html").read_text(encoding="utf-8"))
