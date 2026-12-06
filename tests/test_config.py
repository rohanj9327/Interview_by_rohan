import pytest

from interview_simulator.config import Settings


def make(**kw) -> Settings:
    # _env_file=None: ignore the developer's real .env
    return Settings(_env_file=None, **kw)


def test_defaults():
    s = make()
    assert s.llm_provider == "anthropic"
    assert s.num_questions == 10
    assert s.answer_time_limit_sec == 180
    assert s.tts_voice == "en-US-GuyNeural"


def test_model_for_anthropic():
    s = make()
    assert s.model_for("feedback") == "claude-opus-5-5"
    assert s.model_for("interviewer") == "claude-sonnet-5-5"


def test_model_for_gemini_requires_config():
    s = make(llm_provider="google_genai")
    with pytest.raises(ValueError, match="GEMINI_INTERVIEWER_MODEL"):
        s.model_for("interviewer")
    s = make(llm_provider="google_genai", gemini_interviewer_model="gemini-x-flash")
    assert s.model_for("interviewer") == "gemini-x-flash"


def test_missing_keys():
    s = make(anthropic_api_key=None, tavily_api_key=None)
    assert s.missing_keys() == ["ANTHROPIC_API_KEY"]  # Tavily is optional
    s = make(llm_provider="google_genai", google_api_key="k")
    assert s.missing_keys() == []


@pytest.mark.parametrize(
    ("flag", "key", "expected"),
    [(True, "t", True), (True, None, False), (True, "", False), (False, "t", False), (False, None, False)],
)
def test_web_search_enabled(flag, key, expected):
    assert make(web_search=flag, tavily_api_key=key).web_search_enabled is expected


def test_web_search_accepts_on_off():
    assert make(web_search="off", tavily_api_key="t").web_search_enabled is False
    assert make(web_search="on", tavily_api_key="t").web_search_enabled is True


def test_data_path_created(tmp_path):
    s = make(data_dir=tmp_path / "runtime")
    assert s.data_path.exists()
