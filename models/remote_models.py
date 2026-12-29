"""Client of a Facet model server: runs the scoring models on another machine.

A scan decodes its photos here and asks ``model_server.py`` for the numbers. The server runs
the same model code, so a pass gets the answer the local model would have given. It is off
until ``model_server.url`` is set in ``scoring_config.json``::

    "model_server": {
        "url": "http://gpu-box:5050",
        "token_env": "FACET_MODEL_SERVER_TOKEN",
        "models": "all",
        "timeout_seconds": 300
    }

A photo travels once, as the decoded pixels and under the hash of them. A model request then
names the hashes, and the server asks for the photos it does not hold. So all passes of a scan
share one upload, and a server that was restarted in between simply asks again.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import quote, urlparse

import utils.cpu_limit  # noqa: F401  (before NumPy, which reads the limit only once)

import numpy as np

from utils.photo_pixels import PhotoPixels
from utils.version import current_version

logger = logging.getLogger("facet.remote_models")

CONFIG_SECTION = "model_server"
DEFAULT_TOKEN_ENV = "FACET_MODEL_SERVER_TOKEN"
DEFAULT_TIMEOUT_SECONDS = 300
ALL_MODELS = "all"

SCORE_MODELS = frozenset({
    'topiq', 'hyperiqa', 'dbcnn', 'musiq', 'musiq-koniq', 'clipiqa+',
    'topiq_iaa', 'topiq_nr_face', 'liqe', 'aesthetic_v25', 'deqa'})
FACE_MODELS = frozenset({'insightface', 'faces_permissive'})
REMOTE_MODELS = SCORE_MODELS | FACE_MODELS | {'clip', 'saliency'}

SHAPE_HEADER = "X-Facet-Shape"
TRANSPARENCY_HEADER = "X-Facet-Transparency"

# A first load may download the weights.
LOAD_TIMEOUT_SECONDS = 1800
# How long a server that does not answer is waited for: a restart takes less.
OUTAGE_SECONDS = 90
RETRY_PAUSE_SECONDS = 3
# Photos named in one request, so that a server holds few of them at a time.
PHOTOS_PER_REQUEST = 8
_BYTES_KEY = "$bytes"


class RemoteModelError(RuntimeError):
    """The model server refused a request, failed it, or could not be reached."""


def encode_result(value: Any) -> Any:
    """``value`` as JSON types: bytes become base64, NumPy values plain Python ones."""
    if isinstance(value, bytes):
        return {_BYTES_KEY: base64.b64encode(value).decode('ascii')}
    if isinstance(value, np.ndarray):
        return encode_result(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): encode_result(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_result(item) for item in value]
    return value


def decode_result(value: Any) -> Any:
    """The inverse of :func:`encode_result`."""
    if isinstance(value, dict):
        if value.keys() == {_BYTES_KEY}:
            return base64.b64decode(value[_BYTES_KEY])
        return {key: decode_result(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_result(item) for item in value]
    return value


def photo_digest(rgb: np.ndarray, transparency: Iterable[int] | None = None) -> str:
    """The name of a photo on the server: a hash of its pixels, shape and transparent colour."""
    digest = hashlib.sha256(repr((rgb.shape, transparency and tuple(transparency))).encode())
    digest.update(np.ascontiguousarray(rgb).data)
    return digest.hexdigest()


def result_settings(model_name: str, config: Any, clip_config: Mapping) -> dict:
    """The settings of ``model_name`` that change its results.

    Client and server compare them before the first photo. Embeddings of two image models in
    one library cannot be compared, and faces found by two sets of thresholds should not mix.
    """
    if model_name == 'clip':
        return {key: clip_config.get(key) for key in ('model_name', 'pretrained', 'embedding_dim')}
    if model_name in FACE_MODELS:
        processing = config.get_face_processing_settings()
        return {**config.get_face_detection_settings(),
                **{key: processing.get(key) for key in ('face_thumbnail_size', 'face_thumbnail_quality')}}
    if model_name == 'saliency':
        settings = config.get_model_config().get('saliency', {})
        return {key: value for key, value in settings.items() if key != 'description'}
    return {}


def _as_photo(image: Any) -> PhotoPixels:
    if isinstance(image, PhotoPixels):
        return image
    return PhotoPixels(np.array(image.convert('RGB')), image.info)


class RemoteModelClient:
    """Requests to one model server."""

    def __init__(self, url: str, token: str = "", models: str | Iterable[str] = ALL_MODELS,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise ValueError(f"model_server.url must be an http or https address, got {url!r}")
        names = REMOTE_MODELS if models == ALL_MODELS else frozenset(models)
        if unknown := names - REMOTE_MODELS:
            raise ValueError(f"model_server.models names what a server cannot run: "
                             f"{', '.join(sorted(unknown))} (possible: {', '.join(sorted(REMOTE_MODELS))})")
        self.url = url.rstrip('/')
        self.models = names
        self.timeout = timeout
        self._token = token
        self._clock = clock
        self._sleep = sleep

    @classmethod
    def from_config(cls, config: Mapping) -> RemoteModelClient | None:
        """The client ``scoring_config.json`` asks for, or None while no address is set."""
        section = config.get(CONFIG_SECTION) or {}
        if not section.get('url'):
            return None
        return cls(section['url'],
                   token=os.environ.get(section.get('token_env') or DEFAULT_TOKEN_ENV, '').strip(),
                   models=section.get('models', ALL_MODELS),
                   timeout=float(section.get('timeout_seconds', DEFAULT_TIMEOUT_SECONDS)))

    def _request(self, method: str, path: str, body: Any = None, headers: Mapping | None = None,
                 timeout: float | None = None) -> tuple[int, dict]:
        """Status and JSON of one request. A server that does not answer is waited for."""
        sent = {'Authorization': f'Bearer {self._token}', **(headers or {})}
        request = urllib_request.Request(self.url + path, data=body, headers=sent, method=method)
        give_up = self._clock() + OUTAGE_SECONDS
        while True:
            try:
                with urllib_request.urlopen(request, timeout=timeout or self.timeout) as response:
                    return response.status, json.loads(response.read() or b'{}')
            except urllib_error.HTTPError as ex:
                answer = ex.read()
                try:
                    return ex.code, json.loads(answer)
                except ValueError:
                    return ex.code, {'detail': answer.decode('utf-8', 'replace')[:200]}
            except (OSError, ValueError) as ex:
                # A timeout is an answer too slow to wait for again, not a server that is starting.
                timed_out = isinstance(getattr(ex, 'reason', ex), TimeoutError)
                if timed_out or self._clock() >= give_up:
                    raise RemoteModelError(f"model server {self.url} did not answer: {ex}") from ex
                logger.debug("Model server not reachable, trying again: %s", ex)
            self._sleep(RETRY_PAUSE_SECONDS)

    def _refusal(self, status: int, answer: Mapping) -> RemoteModelError:
        hint = " (is the token the same on both sides?)" if status in (401, 403) else ""
        return RemoteModelError(f"model server {self.url} answered {status}: {answer.get('detail')}{hint}")

    def _post(self, path: str, payload: Mapping, timeout: float | None = None) -> tuple[int, dict]:
        return self._request('POST', path, json.dumps(payload).encode(),
                             {'Content-Type': 'application/json'}, timeout)

    def load(self, model_name: str, settings: Mapping) -> None:
        """Have the server load ``model_name`` and make sure that it would run it like this machine."""
        status, answer = self._post(f'/v1/models/{quote(model_name, safe="")}/load', {}, LOAD_TIMEOUT_SECONDS)
        if status != 200:
            raise self._refusal(status, answer)
        expected, served = encode_result(settings), answer.get('settings', {})
        different = sorted(key for key in expected.keys() | served.keys()
                           if expected.get(key) != served.get(key))
        if different:
            raise RemoteModelError(
                f"model server {self.url} runs {model_name} with other settings ("
                + "; ".join(f"{key}: here {expected.get(key)!r}, there {served.get(key)!r}" for key in different)
                + "). Give both the same scoring_config.json and models.vram_profile")
        if answer.get('version') != current_version():
            logger.warning("The model server runs Facet %s, this is %s: scores can differ.",
                           answer.get('version'), current_version())

    def _upload(self, digest: str, photo: PhotoPixels, transparency: tuple | None) -> None:
        headers = {'Content-Type': 'application/octet-stream',
                   SHAPE_HEADER: f'{photo.height},{photo.width}'}
        if transparency is not None:
            headers[TRANSPARENCY_HEADER] = ','.join(map(str, transparency))
        body = memoryview(np.ascontiguousarray(photo.rgb)).cast('B')
        status, answer = self._request('PUT', f'/v1/photos/{digest}', body, headers)
        if status != 200:
            raise self._refusal(status, answer)

    def run(self, model_name: str, images: list) -> list:
        """The server's result for each of ``images``, in their order."""
        results: list = []
        for start in range(0, len(images), PHOTOS_PER_REQUEST):
            results += self._run_batch(model_name, images[start:start + PHOTOS_PER_REQUEST])
        return results

    def _run_batch(self, model_name: str, images: list) -> list:
        photos: dict[str, tuple[PhotoPixels, tuple | None]] = {}
        digests = []
        for image in images:
            photo = _as_photo(image)
            colour = photo.info.get('transparency')
            transparency = tuple(colour) if isinstance(colour, (tuple, list)) else None
            digests.append(photo_digest(photo.rgb, transparency))
            photos[digests[-1]] = (photo, transparency)

        path = f'/v1/models/{quote(model_name, safe="")}/run'
        # Twice is the normal way (ask, upload, ask again); once more for a restart in between.
        for _attempt in range(3):
            status, answer = self._post(path, {'photos': digests})
            if status != 409:
                break
            for digest in answer['missing']:
                self._upload(digest, *photos[digest])
        if status != 200:
            raise self._refusal(status, answer)
        results = decode_result(answer['results'])
        if len(results) != len(images):
            raise RemoteModelError(f"model server {self.url} sent {len(results)} results for {len(images)} photos")
        return results

    def model(self, model_name: str, clip_config: Mapping) -> Any:
        """The stand-in for a loaded ``model_name``, with the methods the passes call."""
        if model_name == 'clip':
            return {'model': RemoteEmbedder(self), 'preprocess': None,
                    'model_name': clip_config.get('model_name'),
                    'embedding_dim': clip_config.get('embedding_dim'),
                    'backend': clip_config.get('backend', 'open_clip')}
        if model_name in FACE_MODELS:
            return RemoteFaceAnalyzer(self, model_name)
        return RemoteScorer(self, model_name)


class RemoteEmbedder:
    """Stands in for the image tower of the embedding model."""

    def __init__(self, client: RemoteModelClient) -> None:
        self._client = client

    def embed_photos(self, photos: list) -> np.ndarray:
        """One unit-length float32 row per photo."""
        rows = [np.frombuffer(row, dtype=np.float32) for row in self._client.run('clip', photos)]
        return np.stack(rows)


class RemoteScorer:
    """Stands in for a model with ``score_batch``: the quality models and the subject finder."""

    def __init__(self, client: RemoteModelClient, model_name: str) -> None:
        self._client = client
        self.model_name = model_name

    def score_batch(self, images: list, _gray_planes: list | None = None) -> list:
        """One result per photo. The server makes the gray planes of the subject finder itself."""
        return self._client.run(self.model_name, images)


class RemoteFaceAnalyzer:
    """Stands in for a face analyzer."""

    def __init__(self, client: RemoteModelClient, model_name: str) -> None:
        self._client = client
        self._model_name = model_name

    def analyze_faces(self, img_cv: np.ndarray) -> dict:
        """What the analyzer on the server found in one BGR photo."""
        [answer] = self._client.run(self._model_name, [PhotoPixels(img_cv[:, :, ::-1])])
        if 'error' in answer:
            raise RemoteModelError(f"{self._model_name} failed on the model server: {answer['error']}")
        return answer['faces']
