"""The model server and its client, talking over real HTTP. Only the models are fakes."""

import contextlib
import json
import socket
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import uvicorn
from PIL import Image

import model_server
from config import ScoringConfig
from models.model_manager import ModelManager
from models.remote_models import (
    REMOTE_MODELS, RemoteModelClient, RemoteModelError, decode_result, encode_result, photo_digest)
from tests.conftest import wait_until
from utils.photo_pixels import PhotoPixels

TOKEN = "a-long-secret"


def _photo(seed=0, height=6, width=4, info=None):
    rgb = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return PhotoPixels(rgb, info)


class _Scorer:
    """Scores a photo by its first red value, so every photo has an answer of its own."""

    def __init__(self):
        self.calls = []

    def score_batch(self, photos):
        self.calls.append(photos)
        return [None if photo.rgb[0, 0, 0] == 255 else float(photo.rgb[0, 0, 0]) / 3 for photo in photos]


class _SubjectFinder:
    def score_batch(self, photos, gray_planes):
        return [{'subject_sharpness': float(gray().mean()), 'subject_bbox': [0, 0, *photo.size]}
                for photo, gray in zip(photos, gray_planes)]


class _Analyzer:
    def analyze_faces(self, img_cv):
        if img_cv.shape[0] == 1:
            raise ValueError("too flat")
        return {'face_obj': object(), 'face_count': 1, 'face_area': np.int64(7), 'bbox': np.array([1, 2, 3, 4]),
                'face_details': [{'embedding': img_cv.tobytes(), 'smile_score': None}]}


class _Manager:
    device = 'cpu'

    def __init__(self):
        self.models = {}
        self.available = {'topiq': _Scorer(), 'saliency': _SubjectFinder(), 'insightface': _Analyzer(),
                          'clip': {'model': SimpleNamespace()}}

    def load_model_only(self, name):
        if name in self.available:
            self.models[name] = self.available[name]
        return self.models.get(name)

    def get_clip_config(self):
        return {'model_name': 'siglip', 'embedding_dim': 1152}

    def unload_all(self):
        self.models.clear()


@pytest.fixture
def config():
    return ScoringConfig(validate=False)


@pytest.fixture
def manager():
    return _Manager()


@pytest.fixture
def runner(config, manager):
    return model_server.ModelRunner(config, manager, model_server.PhotoStore(10 ** 6))


@contextlib.contextmanager
def _serving(runner, port=0, token=TOKEN):
    server = uvicorn.Server(uvicorn.Config(
        model_server.create_app(runner, token), host='127.0.0.1', port=port, log_level='error'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until(lambda: server.started)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture
def url(runner):
    with _serving(runner) as address:
        yield address


@pytest.fixture
def client(url):
    return RemoteModelClient(url, TOKEN)


class TestResults:
    def test_what_a_pass_stores_survives_the_way(self):
        value = {'a': b'\x00\xff', 'b': np.float32(0.1), 'c': [np.arange(2), None, 1 / 3], 'd': np.int64(5)}
        assert decode_result(json.loads(json.dumps(encode_result(value)))) == {
            'a': b'\x00\xff', 'b': float(np.float32(0.1)), 'c': [[0, 1], None, 1 / 3], 'd': 5}

    def test_the_digest_tells_shape_and_transparent_colour_apart(self):
        flat = np.zeros((2, 6, 3), np.uint8)
        assert len({photo_digest(flat), photo_digest(flat.reshape(3, 4, 3)), photo_digest(flat, (0, 0, 0))}) == 3


class TestRequests:
    def test_every_photo_gets_its_own_score_in_order(self, client, manager):
        photos = [_photo(seed) for seed in range(20)]   # more than one request holds
        assert RemoteScores(client).of(photos) == [
            None if p.rgb[0, 0, 0] == 255 else float(p.rgb[0, 0, 0]) / 3 for p in photos]

    def test_the_server_scores_the_same_pixels(self, client, manager):
        photo = _photo(info={'transparency': (1, 2, 3)})
        client.run('topiq', [photo])
        [[received]] = manager.available['topiq'].calls
        assert np.array_equal(received.rgb, photo.rgb)
        assert received.info == {'transparency': (1, 2, 3)}

    def test_a_pillow_image_arrives_as_its_pixels(self, client, manager):
        client.run('topiq', [Image.new('RGB', (5, 3), (9, 8, 7))])
        [[received]] = manager.available['topiq'].calls
        assert received.size == (5, 3)
        assert received.rgb[0, 0].tolist() == [9, 8, 7]

    def test_a_photo_travels_once_for_all_models(self, client, monkeypatch):
        sent = []
        upload = client._upload
        monkeypatch.setattr(client, '_upload', lambda digest, *rest: (sent.append(digest), upload(digest, *rest)))
        photo = _photo()
        client.run('topiq', [photo])
        client.run('saliency', [photo])
        client.model('insightface', {}).analyze_faces(photo.bgr())
        assert len(sent) == 1

    def test_photos_the_server_lost_are_sent_again(self, client, runner):
        photo = _photo()
        first = client.run('topiq', [photo])
        runner.photos.clear()
        assert client.run('topiq', [photo]) == first

    def test_the_subject_finder_gets_the_gray_plane(self, client):
        photo = _photo()
        [found] = client.model('saliency', {}).score_batch([photo], [lambda: pytest.fail("made here")])
        assert found == {'subject_sharpness': float(photo.gray().mean()), 'subject_bbox': [0, 0, 4, 6]}

    def test_faces_come_back_without_the_detector_object(self, client):
        photo = _photo()
        found = client.model('insightface', {}).analyze_faces(photo.bgr())
        assert found == {'face_count': 1, 'face_area': 7, 'bbox': [1, 2, 3, 4],
                         'face_details': [{'embedding': photo.bgr().tobytes(), 'smile_score': None}]}

    def test_a_failed_face_search_fails_that_photo(self, client):
        with pytest.raises(RemoteModelError, match="too flat"):
            client.model('insightface', {}).analyze_faces(_photo(height=1).bgr())

    def test_embeddings_keep_their_bytes(self, client, manager):
        torch = pytest.importorskip("torch")
        from models.photo_embedding import embed_photos

        rows = np.random.default_rng(1).random((3, 1152), dtype=np.float32)
        local = {'model': SimpleNamespace(encode_image=lambda inputs: torch.from_numpy(rows)),
                 'preprocess': lambda image: torch.zeros(1), 'backend': 'open_clip'}
        manager.available['clip'] = local
        photos = [_photo(i) for i in range(3)]
        answer = embed_photos(client.model('clip', manager.get_clip_config()), photos, 'cpu')
        assert isinstance(answer, torch.Tensor)
        assert np.array_equal(answer.numpy(), embed_photos(local, photos, 'cpu').numpy())


class RemoteScores:
    def __init__(self, client):
        self._model = client.model('topiq', {})

    def of(self, photos):
        return self._model.score_batch(photos)


class TestRefusals:
    def test_a_wrong_token_is_refused(self, url, manager):
        for token in ("", "wrong", TOKEN + "x"):
            with pytest.raises(RemoteModelError, match="401.*token the same"):
                RemoteModelClient(url, token).run('topiq', [_photo()])
        assert not manager.models

    def test_other_settings_are_refused_before_the_first_photo(self, client, config, manager):
        with pytest.raises(RemoteModelError, match="model_name: here 'other', there 'siglip'"):
            client.load('clip', {'model_name': 'other', 'pretrained': None, 'embedding_dim': 1152})
        client.load('clip', {'model_name': 'siglip', 'pretrained': None, 'embedding_dim': 1152})

    def test_a_model_that_does_not_load_says_so(self, client):
        with pytest.raises(RemoteModelError, match="503.*liqe did not load"):
            client.load('liqe', {})

    def test_an_unknown_model_is_refused(self, client):
        with pytest.raises(RemoteModelError, match="404"):
            client.load('samp_net', {})

    @pytest.mark.parametrize('digest,shape', [
        ('0' * 64, '6,4'), ('short', '6,4'), (None, '6,5'), (None, '6,3'), (None, '-6,4'), (None, '99999,99999')])
    def test_a_photo_that_is_not_what_it_claims_is_refused(self, client, runner, digest, shape):
        photo = _photo()
        status, _ = client._request('PUT', f'/v1/photos/{digest or photo_digest(photo.rgb)}',
                                    photo.rgb.tobytes(), {'X-Facet-Shape': shape})
        assert status == 400
        assert len(runner.photos) == 0

    def test_without_a_token_it_serves_this_machine_only(self, monkeypatch, capsys):
        monkeypatch.delenv('FACET_MODEL_SERVER_TOKEN', raising=False)
        monkeypatch.setattr('sys.argv', ['model_server.py', '--host', '0.0.0.0'])
        with pytest.raises(SystemExit):
            model_server.main()
        assert "without a token" in capsys.readouterr().err


class TestOutage:
    @staticmethod
    def _free_port():
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            return probe.getsockname()[1]

    def test_a_server_that_restarts_is_waited_for(self, runner):
        port = self._free_port()
        serving = _serving(runner, port)
        naps = []

        def sleep(seconds):
            naps.append(seconds)
            if len(naps) == 2:
                serving.__enter__()

        client = RemoteModelClient(f"http://127.0.0.1:{port}", TOKEN, sleep=sleep)
        try:
            assert len(client.run('topiq', [_photo()])) == 1
        finally:
            serving.__exit__(None, None, None)
        assert len(naps) >= 2

    def test_a_server_that_stays_away_ends_the_wait(self):
        now = [0.0]
        client = RemoteModelClient(f"http://127.0.0.1:{self._free_port()}", TOKEN, clock=lambda: now[0],
                                   sleep=lambda seconds: now.__setitem__(0, now[0] + 30))
        with pytest.raises(RemoteModelError, match="did not answer"):
            client.run('topiq', [_photo()])
        assert now[0] == 90


class TestHousekeeping:
    def test_the_oldest_photos_make_room(self):
        photos = [_photo(seed) for seed in range(3)]
        store = model_server.PhotoStore(photos[0].nbytes * 2)
        for name, photo in zip('abc', photos):
            store.put(name, photo)
        assert store.take(['a']) == ([], ['a'])
        assert store.take(['b', 'c'])[0] == photos[1:]

    def test_photos_go_first_and_models_later(self, config, manager):
        now = [0.0]
        runner = model_server.ModelRunner(config, manager, model_server.PhotoStore(10 ** 6), 30, lambda: now[0])
        runner.photos.put('a', _photo())
        runner.run('topiq', [_photo()])
        now[0] = 299
        runner.tidy()
        assert len(runner.photos) == 1
        now[0] = 301
        runner.tidy()
        assert len(runner.photos) == 0
        assert manager.models
        now[0] = 1801
        runner.tidy()
        assert not manager.models


class TestModelManager:
    """Which models leave the machine, and what the memory plan makes of it."""

    @pytest.fixture
    def managed(self, config):
        pytest.importorskip("torch")

        def build(profile='16gb', **section):
            config.config['models']['vram_profile'] = profile
            config.config['model_server'] = {'url': 'http://gpu:5050', **section}
            return ModelManager(config)
        return build

    def test_without_an_address_everything_stays_here(self, managed):
        manager = managed(url='')
        assert manager.model_server is None
        assert not manager.is_remote('topiq')

    def test_a_remote_model_needs_no_memory_here(self, managed):
        manager = managed()
        assert manager.get_model_vram('topiq') == manager.get_model_ram('topiq') == 0
        assert not manager.is_cacheable_model('topiq')
        assert manager.get_model_ram('samp_net') > 0
        assert manager.group_passes_by_vram(['clip', 'topiq', 'saliency', 'insightface', 'samp_net'], 0.0) == [
            ['samp_net', 'clip', 'topiq', 'saliency', 'insightface']]

    def test_the_clip_model_that_also_encodes_text_stays_here(self, managed):
        assert managed('16gb').is_remote('clip')
        assert not managed('legacy').is_remote('clip')

    def test_only_the_named_models_leave(self, managed):
        manager = managed(models=['topiq'])
        assert manager.is_remote('topiq')
        assert not manager.is_remote('saliency')

    def test_the_server_itself_runs_its_models(self, config):
        pytest.importorskip("torch")
        config.config['model_server'] = {'url': 'http://gpu:5050'}
        assert not ModelManager(config, use_model_server=False).is_remote('topiq')

    def test_a_scan_gets_the_stand_in_or_none(self, managed, url, config, monkeypatch):
        monkeypatch.setenv('FACET_MODEL_SERVER_TOKEN', TOKEN)
        manager = managed(url=url)
        assert manager.load_model_only('insightface').analyze_faces(_photo().bgr())['face_count'] == 1
        assert manager.load_model_only('liqe') is None
        config.config['face_detection']['min_face_size'] = 1
        manager.unload_model('insightface')
        assert 'insightface' not in manager.models


class TestOutageDuringAScan:
    """A photo whose optional model was on a server that went away is retried, not saved without the value."""

    @pytest.mark.parametrize('fails_at', ['load', 'run'])
    def test_the_photos_are_recorded_for_a_retry(self, tmp_path, monkeypatch, fails_at):
        pytest.importorskip("torch")
        from db.schema import init_database
        from processing.multi_pass import ChunkedMultiPassProcessor
        from processing.scan_state import ScanRun, get_failed_paths
        from tests.test_multi_pass_pass_failure import _img_data, _StubScorer

        db_path = str(tmp_path / "scan.db")
        init_database(db_path)
        scan_run = ScanRun.start(db_path, "multi-pass", {"directories": []}, 1)
        scorer = _StubScorer(db_path)
        scorer.config.config['models']['vram_profile'] = '16gb'
        scorer.config.config['model_server'] = {'url': 'http://gpu:5050', 'models': ['liqe']}
        manager = ModelManager(scorer.config)

        def gone(*_args):
            raise RemoteModelError("did not answer")
        monkeypatch.setattr(manager.model_server, 'load', gone if fails_at == 'load' else lambda *_args: None)
        monkeypatch.setattr(manager.model_server, 'run', gone)

        processor = ChunkedMultiPassProcessor(scorer, manager, scorer.config.config,
                                              on_error=scan_run.record_failure)
        # Another model has results for the photo: that alone would be enough to save it.
        manager.models['topiq'] = SimpleNamespace(score_batch=lambda photos: [6.0] * len(photos))
        processor.pass_groups = [['topiq', 'liqe']]
        path = str(tmp_path / "a.jpg")
        monkeypatch.setattr(processor, '_load_images', lambda paths, **_kwargs: {p: _img_data() for p in paths})
        processor._process_chunk([path], 0, 1)

        assert scorer.saved == []
        assert get_failed_paths(db_path) == [path]


class TestConfiguration:
    def test_the_shipped_default_is_off(self, config):
        assert RemoteModelClient.from_config(config.config) is None

    @pytest.mark.parametrize('section', [{'url': 'gpu:5050'}, {'url': 'ftp://gpu'},
                                         {'url': 'http://gpu', 'models': ['samp_net']}])
    def test_a_mistake_is_named(self, section):
        with pytest.raises(ValueError, match="model_server"):
            RemoteModelClient.from_config({'model_server': section})

    def test_all_means_every_model_a_server_can_run(self):
        assert RemoteModelClient('http://gpu').models == REMOTE_MODELS
