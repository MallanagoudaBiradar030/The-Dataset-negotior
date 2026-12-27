import os

from dotenv import load_dotenv

load_dotenv()

FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
PROVIDER_TIMEOUT = float(os.getenv("PROVIDER_TIMEOUT", "20"))
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
