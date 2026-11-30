"""配置层：对标 Spring 的 @ConfigurationProperties + application.yml。

pydantic-settings 会自动读 .env 和环境变量 AGENT_BASE_URL / AGENT_API_KEY / AGENT_MODEL_NAME。
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model_name: str = "gpt-4o-mini"

    @property
    def using_mock(self) -> bool:
        return not bool(self.api_key)
