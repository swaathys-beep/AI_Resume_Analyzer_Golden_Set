# AI Resume Analyzer – Golden Set Evaluation

## Project Overview
An AI-powered Resume Analyzer built using FastAPI and a locally hosted Qwen model. It evaluates resumes against a job description, identifies matching and missing skills, and generates a candidate suitability score.

## Technologies Used
- Python 3.13
- FastAPI
- Hugging Face Transformers
- Qwen2.5-0.5B-Instruct
- PyTorch
- PyMuPDF
- Pydantic
- Pytest

## Project Structure
- `app.py` – FastAPI application and resume analysis logic.
- `resume_analyzer.py` – Resume extraction and analysis utilities.
- `test_app.py` – Unit and API validation tests.
- `golden_test_set.json` – Golden evaluation dataset containing 8 resumes.
- `evaluate_golden_set.py` – Script for evaluating model predictions.
- `golden_evaluation_results.csv` – Saved evaluation results.
- `resumes/` – PDF and TXT resume samples.

## API Endpoints

### GET /health
Checks application and model status.

### POST /analyze
Accepts:
- Job description
- Either resume text or a resume file (PDF/TXT)

Returns:
- Candidate name
- Suitability score
- Matched skills
- Missing skills
- Reasoning
- Token usage
- Estimated cost

## Run the Application

Install the required dependencies:

```bash
py -3.13 -m pip install fastapi uvicorn python-multipart transformers torch pymupdf pydantic
```

Start the server:

```bash
py -3.13 -m uvicorn app:app --reload
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

## Run Unit Tests

```bash
py -3.13 -m pytest test_app.py -v
```

**Result:** 16 tests passed.

## Golden Set Evaluation

Run:

```bash
py -3.13 evaluate_golden_set.py
```

Eight resumes were evaluated against a Python Developer job description.

| Metric | Result |
|---|---:|
| Precision | 44.12% |
| Recall | 88.24% |
| F1-score | 58.82% |
| Successfully evaluated | 8/8 |

Results are saved in `golden_evaluation_results.csv`.

## Key Learnings
- Integrating a local Hugging Face language model with FastAPI.
- Extracting text from PDF and TXT resumes.
- Validating API inputs and handling errors.
- Using structured JSON output from an LLM.
- Implementing retry handling for invalid model responses.
- Validating predicted skills against resume evidence.
- Writing automated tests with Pytest.
- Evaluating model performance using Precision, Recall and F1-score.

## Limitations
- The small local language model can generate unsupported skills.
- Candidate name extraction may contain spelling errors.
- Skill matching requires further improvement.
- Evaluation results depend on the golden dataset and its expected labels.

## Conclusion
The project demonstrates an end-to-end local AI Resume Analyzer with API integration, input validation, automated testing and golden-set evaluation.
