from app.core.config import Settings


def test_railway_postgres_urls_use_psycopg_driver():
    cases = {
        "postgres://user:pass@db.railway.internal:5432/app?sslmode=require": "postgresql+psycopg://user:pass@db.railway.internal:5432/app?sslmode=require",
        "postgresql://user:pass@db.railway.internal:5432/app": "postgresql+psycopg://user:pass@db.railway.internal:5432/app",
        "postgresql+psycopg://user:pass@localhost:5432/app": "postgresql+psycopg://user:pass@localhost:5432/app",
    }
    for given, expected in cases.items():
        assert Settings(database_url=given).database_url == expected
