# Lab 10 - Agentic AI with CrewAI

**Setup:** two-agent sequential crew. Agent 1 is a Senior Researcher (Serper web-search tool, when the key is valid), Agent 2 is a Senior Writer (no tools). The LLM is Gemini (`gemini-3.1-flash-lite-preview` in the saved run). Keys come from Colab Secrets, never from the code.

## Results (from the saved notebook outputs)
- **Assignment 4 (searches):** 0. The saved run's researcher had no search tool (`Researcher's tools: none`), so the Step 8 trace has no `Using Tool` lines.
- **Assignment 5 / Exercise 2 (temperature, topic `manus ai vs v0.app`):** 0.0 gives a consistent, sectioned article that stays close to the research; 1.0 gives more varied wording and structure and adds new angles, with a higher risk of unsupported claims.
- **Exercise 3 (no search tool):** the output contains specific capability claims and predictions that cannot be known without a search (listed in the notebook).
- **Exercise 4 (Editor agent):** the Fact-Check Editor flagged 4 unsupported claims, all opinions or speculation, and returned a corrected article. It only checks the article against the researcher's report, so it cannot catch errors the report itself contains.

## Known issues in the saved notebook
- The saved outputs come from different runs. Steps 4 and 5 still show old 403 and Groq `whisper-large-v3` errors, while Steps 8 and the exercises ran on Gemini. Run all cells top to bottom in Colab for a consistent record.
- The Step 8 source cell says `TOPIC = "Gold price"`, but its saved output is for `Machine learning vs Deep learning`.
- With a working Serper tool the search count in Assignment 4 should be re-measured; the 0 above reflects the saved run only.
- The code reads secrets named `Google_API` and `Serper_API`; the notebook text says `GOOGLE_API_KEY` and `SERPER_API_KEY`.

## Files
`lab10_crewai_agents.ipynb` (original lab plus written answers, diagram and results), `lab10_results.pkl` (dictionary of the written answers and generated articles), `output/` (the four articles the notebook saves, copied from the saved run outputs). API keys are not included; add them in Colab Secrets to rerun.
