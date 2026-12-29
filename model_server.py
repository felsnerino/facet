"""
Runs Facet's scoring models for a Facet on another machine.

Start it where the graphics card is, and set ``model_server.url`` in the ``scoring_config.json``
of the Facet that holds the library. That one decodes the photos and keeps the database; this
one answers with scores, faces and embeddings. Photos stay in memory only, and only for a while.

Usage:
    FACET_MODEL_SERVER_TOKEN=... python model_server.py --host 0.0.0.0
    python model_server.py                              # this machine only, no token needed
"""

import argparse
import hmac
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

# Ensure the script's directory is in Python path for local imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

import library_telemetry  # noqa: E402,F401  (before any library that reads these variables)
import utils.cpu_limit  # noqa: E402,F401  (before NumPy, which reads the limit only once)
import numpy as np  # noqa: E402
from fastapi import Depends, FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from models.remote_models import (  # noqa: E402
    DEFAULT_TOKEN_ENV, FACE_MODELS, PHOTOS_PER_REQUEST, REMOTE_MODELS, SHAPE_HEADER,
    TRANSPARENCY_HEADER, encode_result, photo_digest, result_settings)
from utils.photo_pixels import PhotoPixels  # noqa: E402
from utils.version import current_version  # noqa: E402

logger = logging.getLogger("facet.model_server")

DEFAULT_PORT = 5050
DEFAULT_PHOTO_MEMORY_GB = 4.0
DEFAULT_IDLE_MINUTES = 30.0
# Photos are gone this long after the last request, whatever happens to the models.
PHOTO_SECONDS = 300
HOUSEKEEPING_SECONDS = 15
BYTES_PER_GB = 1024 ** 3
LOOPBACK_HOSTS = ('127.0.0.1', '::1', 'localhost')
_DIGEST = re.compile(r'[0-9a-f]{64}')


class PhotoStore:
    """The photos of the running scan, in memory. The least recently used one goes first."""

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = capacity_bytes
        self._photos: OrderedDict[str, PhotoPixels] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def put(self, digest: str, photo: PhotoPixels) -> None:
        with self._lock:
            if digest in self._photos:
                self._photos.move_to_end(digest)
                return
            self._photos[digest] = photo
            self._bytes += photo.nbytes
            while self._bytes > self.capacity_bytes and len(self._photos) > 1:
                _, dropped = self._photos.popitem(last=False)
                self._bytes -= dropped.nbytes

    def take(self, digests: list[str]) -> tuple[list[PhotoPixels], list[str]]:
        """The photos of ``digests``, and the digests that are not here (then without photos)."""
        with self._lock:
            missing = [digest for digest in dict.fromkeys(digests) if digest not in self._photos]
            if missing:
                return [], missing
            for digest in digests:
                self._photos.move_to_end(digest)
            return [self._photos[digest] for digest in digests], []

    def clear(self) -> None:
        with self._lock:
            self._photos.clear()
            self._bytes = 0

    def __len__(self) -> int:
        return len(self._photos)


class ModelRunner:
    """Loads the models on demand and runs one request at a time on them."""

    def __init__(self, config: Any, manager: Any, photos: PhotoStore, idle_minutes: float = DEFAULT_IDLE_MINUTES,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.photos = photos
        self._config = config
        self._manager = manager
        self._idle_seconds = idle_minutes * 60
        self._clock = clock
        self._last_used = clock()
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        return self._manager.device

    def loaded(self) -> list[str]:
        return sorted(self._manager.models)

    def touch(self) -> None:
        self._last_used = self._clock()

    def _model(self, model_name: str) -> Any:
        model = self._manager.load_model_only(model_name)
        if model is None:
            raise HTTPException(503, f"{model_name} did not load; the log of the model server says why")
        return model

    def load(self, model_name: str) -> dict:
        """Load ``model_name`` and return the settings it runs with."""
        with self._lock:
            self._model(model_name)
            self.touch()
        return result_settings(model_name, self._config, self._manager.get_clip_config())

    def run(self, model_name: str, photos: list[PhotoPixels]) -> list:
        """One result per photo, in the form ``models.remote_models`` hands to the scan."""
        with self._lock:
            model = self._model(model_name)
            try:
                if model_name == 'clip':
                    from models.photo_embedding import embed_photos
                    rows = embed_photos(model, photos, self.device).float().cpu().numpy()
                    return [row.astype(np.float32).tobytes() for row in rows]
                if model_name in FACE_MODELS:
                    return [self._faces(model, photo) for photo in photos]
                if model_name == 'saliency':
                    return model.score_batch(photos, [photo.gray for photo in photos])
                return model.score_batch(photos)
            finally:
                self.touch()

    @staticmethod
    def _faces(analyzer: Any, photo: PhotoPixels) -> dict:
        try:
            found = analyzer.analyze_faces(photo.bgr())
        except Exception as ex:
            logger.exception("Face detection failed")
            return {'error': str(ex) or type(ex).__name__}
        found.pop('face_obj', None)   # the detector's own object; the scan does not read it
        return {'faces': found}

    def tidy(self) -> None:
        """Drop the photos, and later the models, that nobody has asked for lately."""
        idle = self._clock() - self._last_used
        if idle > PHOTO_SECONDS:
            self.photos.clear()
        if not self._idle_seconds or idle <= self._idle_seconds or not self._manager.models:
            return
        with self._lock:
            if self._clock() - self._last_used > self._idle_seconds:
                self._manager.unload_all()
                logger.info("Models unloaded after %.0f idle minutes", self._idle_seconds / 60)


class RunRequest(BaseModel):
    """The photos a model is asked about, by digest."""

    photos: list[str] = Field(min_length=1, max_length=PHOTOS_PER_REQUEST)


async def _read_exactly(request: Request, size: int) -> bytearray:
    body = bytearray(size)
    filled = 0
    async for part in request.stream():
        if filled + len(part) > size:
            raise HTTPException(400, "the photo is larger than its shape")
        body[filled:filled + len(part)] = part
        filled += len(part)
    if filled != size:
        raise HTTPException(400, "the photo is smaller than its shape")
    return body


def _numbers(request: Request, header: str, count: int, low: int, high: int) -> tuple[int, ...]:
    text = request.headers.get(header, '')
    if not re.fullmatch(r'\d{1,9}(,\d{1,9})*', text):
        raise HTTPException(400, f"{header} must be {count} numbers")
    numbers = tuple(map(int, text.split(',')))
    if len(numbers) != count or not all(low <= number <= high for number in numbers):
        raise HTTPException(400, f"{header} must be {count} numbers from {low} to {high}")
    return numbers


def create_app(runner: ModelRunner, token: str = "") -> FastAPI:
    """The HTTP interface of ``runner``. With a ``token``, every request but /health must carry it."""

    def authorize(request: Request) -> None:
        sent = request.headers.get('Authorization', '').removeprefix('Bearer ')
        if token and not hmac.compare_digest(sent.encode(), token.encode()):
            raise HTTPException(401, "wrong or missing token")

    def known(model_name: str) -> str:
        if model_name not in REMOTE_MODELS:
            raise HTTPException(404, f"no such model: {model_name}")
        return model_name

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop = threading.Event()

        def housekeeping() -> None:
            while not stop.wait(HOUSEKEEPING_SECONDS):
                try:
                    runner.tidy()
                except Exception:
                    logger.exception("Housekeeping failed")

        threading.Thread(target=housekeeping, name='housekeeping', daemon=True).start()
        yield
        stop.set()

    app = FastAPI(title="Facet model server", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get('/health')
    def health() -> dict:
        return {'status': 'ok', 'version': current_version(), 'device': runner.device, 'loaded': runner.loaded()}

    @app.put('/v1/photos/{digest}', dependencies=[Depends(authorize)])
    async def put_photo(digest: str, request: Request) -> dict:
        height, width = _numbers(request, SHAPE_HEADER, 2, 1, 10 ** 6)
        size = height * width * 3
        if not _DIGEST.fullmatch(digest) or size > runner.photos.capacity_bytes:
            raise HTTPException(400, "not a digest, or a photo larger than the memory for photos")
        colour = (_numbers(request, TRANSPARENCY_HEADER, 3, 0, 65535)
                  if TRANSPARENCY_HEADER in request.headers else None)
        rgb = np.frombuffer(await _read_exactly(request, size), np.uint8).reshape(height, width, 3)
        if photo_digest(rgb, colour) != digest:
            raise HTTPException(400, "the photo does not match its digest")
        runner.photos.put(digest, PhotoPixels(rgb, {'transparency': colour} if colour else None))
        runner.touch()
        return {}

    @app.post('/v1/models/{model_name}/load', dependencies=[Depends(authorize)])
    def load(model_name: str) -> dict:
        return {'settings': encode_result(runner.load(known(model_name))), 'version': current_version()}

    @app.post('/v1/models/{model_name}/run', dependencies=[Depends(authorize)])
    def run(model_name: str, asked: RunRequest) -> Any:
        photos, missing = runner.photos.take(asked.photos)
        if missing:
            return JSONResponse({'missing': missing}, status_code=409)
        try:
            return JSONResponse({'results': encode_result(runner.run(known(model_name), photos))})
        except HTTPException:
            raise
        except Exception as ex:
            logger.exception("%s failed", model_name)
            raise HTTPException(500, f"{model_name} failed: {ex}") from ex

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs Facet's scoring models for a Facet on another machine")
    parser.add_argument('--host', default='127.0.0.1',
                        help='Address to listen on (default: 127.0.0.1, this machine only)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help=f'Port (default: {DEFAULT_PORT})')
    parser.add_argument('--config', default=None, help='Path to scoring_config.json')
    parser.add_argument('--token-env', default=DEFAULT_TOKEN_ENV,
                        help=f'Environment variable that holds the token (default: {DEFAULT_TOKEN_ENV})')
    parser.add_argument('--photo-memory-gb', type=float, default=DEFAULT_PHOTO_MEMORY_GB,
                        help=f'Memory for photos (default: {DEFAULT_PHOTO_MEMORY_GB:g})')
    parser.add_argument('--idle-minutes', type=float, default=DEFAULT_IDLE_MINUTES,
                        help=f'Unload the models after this time without a request; 0 keeps them '
                             f'(default: {DEFAULT_IDLE_MINUTES:g})')
    args = parser.parse_args()

    token = os.environ.get(args.token_env, '').strip()
    if not token and args.host not in LOOPBACK_HOSTS:
        parser.error(f"set {args.token_env} to a long random value: without a token the server "
                     "listens on this machine only")

    from api import configure_logging
    configure_logging()

    import uvicorn

    from config import ScoringConfig
    from models.model_manager import ModelManager

    config = ScoringConfig(args.config)
    manager = ModelManager(config, use_model_server=False)
    runner = ModelRunner(config, manager, PhotoStore(int(args.photo_memory_gb * BYTES_PER_GB)), args.idle_minutes)
    logger.info("Facet model server on %s:%d, models on %s", args.host, args.port, runner.device)
    uvicorn.run(create_app(runner, token), host=args.host, port=args.port, access_log=False)


if __name__ == '__main__':
    main()
