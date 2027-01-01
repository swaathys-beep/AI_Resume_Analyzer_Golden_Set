# AI Resume Analyzer – Golden Set Evaluation

## 1. Project Overview

An AI-powered Resume Analyzer built using FastAPI and a locally hosted Qwen2.5-0.5B-Instruct language model.

The application evaluates a resume against a job description, identifies matching and missing skills, generates a suitability score, and provides reasoning for the result.

The project also includes automated API tests and golden-set evaluation to assess model performance.

## 2. Technologies Used

- Python 3.13
- FastAPI
- Hugging Face Transformers
- Qwen2.5-0.5B-Instruct
- PyTorch
- PyMuPDF
- Pydantic
- Pytest

## 3. Architecture

The application follows this workflow:

1. The user submits a job description and either resume text or a PDF/TXT file.
2. FastAPI validates the request and checks the uploaded file.
3. PyMuPDF extracts text from PDF files. TXT files are decoded as UTF-8.
4. The extracted resume text and job description are passed to the locally loaded Qwen model.
5. The analysis produces structured results, including a suitability score, matched skills, missing skills, and reasoning.
6. FastAPI validates and returns the structured JSON response.

The model is loaded once during application startup and released during shutdown.

## 4. Project Structure

| File / Folder | Description |
|---|---|
| `app.py` | FastAPI application and API endpoints |
| `resume_analyzer.py` | Resume extraction and analysis utilities |
| `test_app.py` | Unit and API validation tests |
| `golden_test_set.json` | Golden evaluation dataset containing 8 resumes |
| `evaluate_golden_set.py` | Golden-set evaluation script |
| `golden_evaluation_results.csv` | Saved evaluation results |
| `resumes/` | PDF and TXT sample resumes |
| `.env.example` | Reference configuration notes; no API keys required |

## 5. Setup and Installation

### Prerequisites

- Python 3.13
- Internet access for initial dependency and model download, if the model is not already cached locally.

### Install Dependencies

Run:

```powershell
py -3.13 -m pip install fastapi uvicorn python-multipart transformers torch pymupdf pydantic pytest
```

The application uses a locally hosted Qwen model. No paid API key is required.

The model must be available locally because the application loads it with `local_files_only=True`.

## 6. Run the Application

Start the FastAPI server:

```powershell
py -3.13 -m uvicorn app:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### API Endpoints

**GET /health**

Checks the application and model status.

**POST /analyze**

Accepts multipart form data containing:

- `job_description` – required job description.
- `resume_file` – PDF or TXT file, or
- `resume_text` – resume content as text.

Exactly one of `resume_file` and `resume_text` must be provided.

### Example cURL Request

To analyze a PDF resume on Windows PowerShell, use:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/analyze" `
  -F "job_description=Python Developer with FastAPI and machine learning experience" `
  -F "resume_file=@resumes/resume_01.pdf"
```

### Response Fields

The API returns structured JSON containing:

- `candidate_name`
- `score`
- `matched_skills`
- `missing_skills`
- `reasoning`
- `token_usage`
- `estimated_cost_usd`

## 7. Input Validation and Error Handling

The API includes validation for:

- Empty job descriptions and resume text.
- Providing both resume inputs or neither.
- Unsupported file formats.
- Uploaded files exceeding the 5 MB limit.
- PDFs without readable text.
- TXT files that are not UTF-8 encoded.

Appropriate HTTP error responses are returned for invalid requests.

## 8. Run Unit Tests

Run:

```powershell
py -3.13 -m pytest test_app.py -v
```

**Recorded result:** 16 tests passed.

## 9. Golden Set Evaluation

Run:

```powershell
py -3.13 evaluate_golden_set.py
```

Eight resumes were evaluated against a Python Developer job description.

### Evaluation Results

| Metric | Result |
|---|---:|
| Precision | 44.12% |
| Recall | 88.24% |
| F1-score | 58.82% |
| Successfully evaluated | 8/8 |

Results are saved in `golden_evaluation_results.csv`.

These metrics reflect performance on the current small golden dataset and should not be treated as representative of all resumes or job descriptions.

## 10. Limitations

- The small local language model may generate inaccurate or unsupported information.
- Candidate name extraction may contain spelling errors.
- Skill matching and suitability scoring require further improvement.
- Results depend on the quality and size of the golden evaluation dataset.
- The model may produce different results for similar inputs.

## 11. Fairness and Responsible Use

The suitability score is an AI-generated estimate, not an objective measure of a candidate's ability or potential.

The system may produce biased or inaccurate results due to limitations in the model, training data, or resume content.

It should be used only as a decision-support tool. Human reviewers must independently assess candidates, verify extracted information, and avoid making hiring decisions solely based on the generated score.

## 12. Key Learnings

- Integrating a local Hugging Face language model with FastAPI.
- Extracting text from PDF and TXT resumes.
- Validating API inputs and handling errors.
- Generating structured JSON output from an LLM.
- Implementing retry handling for invalid model responses.
- Validating predicted skills against resume evidence.
- Writing automated tests using Pytest.
- Evaluating model performance using Precision, Recall, and F1-score.

## 13. Conclusion

This project demonstrates an end-to-end local AI Resume Analyzer with FastAPI integration, resume extraction, input validation, automated testing, and golden-set evaluation.