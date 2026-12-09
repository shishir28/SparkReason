import json

import pytest
import requests

import spark_reason.data as data_mod
from spark_reason.data import DATA_DIR, MATH500_URL, load_math500_test

SAMPLE = [
    {
        "problem": r"What is $\frac{28}{6}$ in lowest terms?",
        "answer": r"\frac{14}{3}",
        "solution": "Divide by 2.",
        "level": 1,
    },
    {"problem": "Is θ ≥ π?", "answer": "No", "solution": "—", "level": 2},  # non-ASCII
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
    """Replace requests.get with a recorder; tests set .response before calling."""

    class Recorder:
        response = FakeResponse(SAMPLE)
        calls = []

        def __call__(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return self.response

    recorder = Recorder()
    recorder.calls = []
    monkeypatch.setattr(data_mod.requests, "get", recorder)
    return recorder


def test_reads_existing_file_without_downloading(tmp_path, fake_get):
    path = tmp_path / "math500.json"
    path.write_text(json.dumps(SAMPLE), encoding="utf-8")
    assert load_math500_test(path) == SAMPLE
    assert fake_get.calls == []


def test_downloads_from_book_repo_when_missing(tmp_path, fake_get):
    assert load_math500_test(tmp_path / "math500.json") == SAMPLE
    assert fake_get.calls == [(MATH500_URL, {"timeout": 30})]


def test_saves_copy_so_second_load_is_offline(tmp_path, fake_get):
    path = tmp_path / "math500.json"
    load_math500_test(path)
    assert json.loads(path.read_text(encoding="utf-8")) == SAMPLE

    fake_get.calls.clear()
    assert load_math500_test(path) == SAMPLE
    assert fake_get.calls == []


def test_save_copy_false_writes_nothing(tmp_path, fake_get):
    path = tmp_path / "math500.json"
    assert load_math500_test(path, save_copy=False) == SAMPLE
    assert not path.exists()


def test_accepts_str_path(tmp_path, fake_get):
    path = tmp_path / "math500.json"
    load_math500_test(str(path))
    assert path.exists()


def test_http_error_raises_and_writes_nothing(tmp_path, fake_get):
    fake_get.response = FakeResponse(status_error=requests.HTTPError("404"))
    path = tmp_path / "math500.json"
    with pytest.raises(requests.HTTPError):
        load_math500_test(path)
    assert not path.exists()


def test_default_path_is_git_ignored_data_dir():
    default = load_math500_test.__defaults__[0]
    assert default == DATA_DIR / "math500_test.json"


@pytest.mark.skipif(
    not (DATA_DIR / "math500_test.json").exists(),
    reason="needs dataset: call load_math500_test() once with network",
)
def test_real_dataset_shape():
    dataset = load_math500_test()
    assert len(dataset) == 500
    assert {"problem", "answer", "solution", "level"} <= dataset[0].keys()
