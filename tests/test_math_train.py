import json

import pytest
import requests

import spark_reason.math_train as math_train_mod
from spark_reason.math_train import (
    DATA_DIR,
    MATH_TRAIN_BACKUP_URL,
    MATH_TRAIN_URL,
    load_math_train,
)

SAMPLE = [
    {
        "problem": r"What is $2 + 3$?",
        "answer": "5",
        "solution": "Add 2 and 3 to get 5.",
        "level": 1,
    },
    {"problem": "Is θ ≥ π?", "answer": "No", "solution": "—", "level": 2},
]


class FakeResponse:
    def __init__(self, payload=None, status_error=None):
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def json(self):
        return self.payload


@pytest.fixture
def fake_get(monkeypatch):
    """Replace requests.get with a programmable sequence of responses/errors."""

    class Recorder:
        responses = [FakeResponse(SAMPLE)]
        calls = []

        def __call__(self, url, **kwargs):
            self.calls.append((url, kwargs))
            item = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
            if isinstance(item, Exception):
                raise item
            return item

    recorder = Recorder()
    recorder.responses = [FakeResponse(SAMPLE)]
    recorder.calls = []
    monkeypatch.setattr(math_train_mod.requests, "get", recorder)
    return recorder


def test_reads_existing_file_without_downloading(tmp_path, fake_get):
    path = tmp_path / "math_train.json"
    path.write_text(json.dumps(SAMPLE), encoding="utf-8")
    assert load_math_train(path) == SAMPLE
    assert fake_get.calls == []


def test_downloads_from_primary_url_when_missing(tmp_path, fake_get):
    assert load_math_train(tmp_path / "math_train.json") == SAMPLE
    assert fake_get.calls == [(MATH_TRAIN_URL, {"timeout": 30})]


def test_falls_back_to_backup_url_on_request_error(tmp_path, fake_get):
    fake_get.responses = [
        requests.ConnectionError("primary unreachable"),
        FakeResponse(SAMPLE),
    ]
    path = tmp_path / "math_train.json"
    assert load_math_train(path) == SAMPLE
    assert fake_get.calls == [
        (MATH_TRAIN_URL, {"timeout": 30}),
        (MATH_TRAIN_BACKUP_URL, {"timeout": 30}),
    ]


def test_falls_back_to_backup_url_on_http_error(tmp_path, fake_get):
    fake_get.responses = [
        FakeResponse(status_error=requests.HTTPError("503")),
        FakeResponse(SAMPLE),
    ]
    path = tmp_path / "math_train.json"
    assert load_math_train(path) == SAMPLE
    assert fake_get.calls == [
        (MATH_TRAIN_URL, {"timeout": 30}),
        (MATH_TRAIN_BACKUP_URL, {"timeout": 30}),
    ]


def test_raises_and_writes_nothing_when_both_urls_fail(tmp_path, fake_get):
    fake_get.responses = [
        FakeResponse(status_error=requests.HTTPError("503")),
        FakeResponse(status_error=requests.HTTPError("404")),
    ]
    path = tmp_path / "math_train.json"
    with pytest.raises(requests.HTTPError):
        load_math_train(path)
    assert not path.exists()


def test_saves_copy_and_creates_parent_dir(tmp_path, fake_get):
    path = tmp_path / "nested" / "math_train.json"
    load_math_train(path)
    assert json.loads(path.read_text(encoding="utf-8")) == SAMPLE

    fake_get.calls.clear()
    assert load_math_train(path) == SAMPLE
    assert fake_get.calls == []


def test_save_copy_false_writes_nothing(tmp_path, fake_get):
    path = tmp_path / "math_train.json"
    assert load_math_train(path, save_copy=False) == SAMPLE
    assert not path.exists()


def test_accepts_str_path(tmp_path, fake_get):
    path = tmp_path / "math_train.json"
    load_math_train(str(path))
    assert path.exists()


def test_default_path_is_git_ignored_data_dir():
    default = load_math_train.__defaults__[0]
    assert default == DATA_DIR / "math_train.json"


@pytest.mark.skipif(
    not (DATA_DIR / "math_train.json").exists(),
    reason="needs dataset: call load_math_train() once with network",
)
def test_real_dataset_shape():
    dataset = load_math_train()
    assert len(dataset) == 12000
    assert {"problem", "answer"} <= dataset[0].keys()
