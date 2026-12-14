# HydraBot smoke test: run from repo root with METACULUS_TOKEN, GEMINI_API_KEY, EXA_API_KEY set:
#   uv run python hydra/smoke_test.py
# Forecasts (and publishes) 1 binary + 1 numeric question in the bot-testing-area tournament.
import asyncio, sys, logging
sys.path.insert(0, '.')  # repo root
logging.basicConfig(level=logging.WARNING)
import main as M
from forecasting_tools import MetaculusClient
async def run():
    client = MetaculusClient()
    qs = client.get_all_open_questions_from_tournament("bot-testing-area")
    by = {}
    for q in qs: by.setdefault(type(q).__name__, q)
    pick = [q for q in qs if type(q).__name__=="BinaryQuestion"][:1] + [q for q in qs if type(q).__name__=="NumericQuestion"][:1]
    print("picked:", [(type(q).__name__, q.page_url) for q in pick])
    bot = M.FallTemplateBot2026(research_reports_per_question=1, predictions_per_research_report=3,
        use_research_summary_to_forecast=False, publish_reports_to_metaculus=True,
        skip_previously_forecasted_questions=False, extra_metadata_in_explanation=True,
        llms={"default": M.GeneralLlm(model="gemini/gemini-3.8-flash", temperature=0.3, timeout=180, allowed_tries=3),
              "summarizer": M.GeneralLlm(model="gemini/gemma-4-31b-it", temperature=0.2, timeout=180, allowed_tries=3),
              "researcher": "smart-searcher/gemini/gemini-3.6-flash",
              "parser": M.GeneralLlm(model="gemini/gemma-4-31b-it", temperature=0, timeout=180, allowed_tries=3)})
    reps = await bot.forecast_questions(pick, return_exceptions=True)
    for r in reps:
        print("RESULT:", type(r).__name__, str(getattr(r,'prediction', r))[:200])
asyncio.run(run())
