from app.core.config import Settings


def test_railway_postgres_urls_use_psycopg_driver():
    cases = {
        "postgres://user:pass@db.railway.internal:5432/app?sslmode=require": "postgresql+psycopg://user:pass@db.railway.internal:5432/app?sslmode=require",
        "postgresql://user:pass@db.railway.internal:5432/app": "postgresql+psycopg://user:pass@db.railway.internal:5432/app",
        "postgresql+psycopg://user:pass@localhost:5432/app": "postgresql+psycopg://user:pass@localhost:5432/app",
    }
    for given, expected in cases.items():
        assert Settings(database_url=given).database_url == expected


def test_cors_origins_accepts_common_render_inputs():
    assert Settings(cors_origins="").cors_origins == ["http://localhost:3000"]
    assert Settings(cors_origins="   ").cors_origins == ["http://localhost:3000"]
    assert Settings(cors_origins="https://a.vercel.app").cors_origins == ["https://a.vercel.app"]
    assert Settings(cors_origins="https://a.vercel.app,https://b.vercel.app").cors_origins == [
        "https://a.vercel.app",
        "https://b.vercel.app",
    ]
    assert Settings(cors_origins='["https://a.vercel.app"]').cors_origins == [
        "https://a.vercel.app"
    ]
