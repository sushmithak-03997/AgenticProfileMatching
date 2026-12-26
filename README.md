# Resume Matching Agent (Milestone 3)

A LangGraph agent that screens 100 resumes against a job description, ranks and explains the best matches, and refines its recommendations through conversation.

## Setup
Python 3.12 and an OpenRouter API key are required.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY="your-key"
python make_resumes.py
python matching_agent.py
```

The default model is `anthropic/claude-sonnet-5.6`. Set `MODEL` to use another. Requests are rate limited, so a search can take about a minute.

## State machine
![State machine](diagram.png)

## Requirement map
| Requirement | Implementation |
|---|---|
| History, requirements, shortlist, reasoning | `State` in `matching_agent.py` |
| File system tools (Milestone 1) | `fs_tools.py` |
| RAG search (Milestone 2) | `rag_pipeline.py`, `rag_tool.py` |
| Requirement extraction, comparison, interview questions | tools in `matching_agent.py` |
| Natural language and refinement | `human_feedback`, `extract_node` |
| Multi-round screening | `search_resumes`, `rank_candidates`, `generate_report` |
| Explainability | `score`, `generate_report` |

## Scoring
The model judges the evidence for each requirement; code calculates the score (must-haves 80, nice-to-haves 20). A missing must-have means NO-HIRE. A partly met must-have or a score below 75 is BORDERLINE.

## What the demo proves
**Demo video:** [Watch the demo](https://drive.google.com/file/d/1p2l6DO5NU8aFnIRTn1WkC4g0m9q3lt9c/view?usp=drive_link)
- **Agentic workflow:** the graph runs from job description to report, then waits for feedback.
- **Reuse of earlier milestones:** file tools read resumes and hybrid RAG shortlists them.
- **Multi-round screening:** 100 resumes, then the top 10, then a recommendation.
- **Conversation and refinement:** search, compare, ask why, and change requirements.
- **Explainability:** strengths, gaps, evidence, suggestions and interview questions.

## Test scenarios
Run `python test_scenarios.py`; transcripts are written to `transcripts/`.

1. Candidate search
2. Top 3 comparison
3. Ranking explanation
4. Changed requirements
5. Interview questions
6. New role

## Data and limitations
The test set has 8 sample resumes and 92 synthetic ones. Memory lasts one session, the first round can miss candidates, and recommendations support a human decision and need bias review.
