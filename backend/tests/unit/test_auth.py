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

        def incr(self, key):
            self.values[key] = self.values.get(key, 0) + 1
            return self.values[key]

        def expire(self, key, seconds):
            pass

    fake = FakeRedis()
    monkeypatch.setattr(ratelimit, "_client", lambda: fake)
    assert ratelimit.allow("chat", "u", 2)
    assert ratelimit.allow("chat", "u", 2)
    assert not ratelimit.allow("chat", "u", 2)
    assert ratelimit.allow("chat", "u", 0)  # 0 disables


def test_rate_limit_fails_open_when_redis_is_down(monkeypatch):
    class Down:
        def incr(self, key):
            raise RuntimeError("redis down")

    monkeypatch.setattr(ratelimit, "_client", lambda: Down())
    assert ratelimit.allow("chat", "u", 1) is True
