import pytest

from app.core import auth, ratelimit


def test_sign_and_verify_roundtrip():
    uid = auth.new_user_id()
    token = auth.sign_token(uid, ttl_s=60)
    assert auth.verify_token(token) == uid
    assert auth.verify_token(token + "x") is None
    assert auth.verify_token("garbage") is None
    assert auth.verify_token(None) is None


def test_expired_token_is_rejected():
    assert auth.verify_token(auth.sign_token("web-abc", ttl_s=-1)) is None


def test_tampered_user_id_is_rejected():
    user, exp, sig = auth.sign_token("web-abc", ttl_s=60).split(".")
    assert auth.verify_token(f"web-evil.{exp}.{sig}") is None
    assert auth.verify_token(f"{user}.{int(exp) + 999}.{sig}") is None


def test_rate_limit_counts_within_window(monkeypatch):
    class FakeRedis:
        def __init__(self):
            self.values = {}

        def incrby(self, key, n):
            self.values[key] = self.values.get(key, 0) + n
            return self.values[key]

        def expire(self, key, seconds):
            pass

    fake = FakeRedis()
    monkeypatch.setattr(ratelimit, "_client", lambda: fake)
    assert ratelimit.allow("chat", "u", 2)
    assert ratelimit.allow("chat", "u", 2)
    assert not ratelimit.allow("chat", "u", 2)
    assert ratelimit.allow("chat", "u", 0)  # 0 disables


class Down:
    def incrby(self, key, n):
        raise RuntimeError("redis down")

    get = incrby


@pytest.mark.parametrize("client", [None, Down()], ids=["disabled", "down"])
def test_limits_still_hold_without_redis(monkeypatch, client):
    monkeypatch.setattr(ratelimit, "_client", lambda: client)
    monkeypatch.setattr(ratelimit, "_memory", ratelimit._Memory())
    monkeypatch.setattr(ratelimit.time, "time", lambda: 1000.0)
    assert [ratelimit.allow("chat", "u", 2) for _ in range(3)] == [True, True, False]
    assert ratelimit.allow("chat", "other", 2)
    monkeypatch.setattr(ratelimit.time, "time", lambda: 1100.0)  # next window
    assert ratelimit.allow("chat", "u", 2)
    assert len(ratelimit._memory._counts) == 1  # expired counters don't pile up
