import uvicorn

from src.config import settings
from src.web.app import create_app

app = create_app(auto_start=True)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=settings.web_port,
        reload=False,
    )
