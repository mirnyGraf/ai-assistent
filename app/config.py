from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    chat_model_api_key: str
    chat_model: str
    chat_model_provider: str
    max_distance: float
    embedding_model: str
    embedding_dimensions: int
    database_url: str

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", case_sensitive=False, extra="ignore"
    )


settings = Settings()
