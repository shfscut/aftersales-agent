from aftersales.config import Settings
from aftersales.setup import missing_keys


def test_missing_keys_are_named():
    keys = {"llm_api_key": "", "siliconflow_api_key": ""}
    assert missing_keys(Settings(_env_file=None, **keys)) == ["LLM_API_KEY", "SILICONFLOW_API_KEY"]
    assert missing_keys(Settings(_env_file=None, llm_api_key="k", siliconflow_api_key="k")) == []
