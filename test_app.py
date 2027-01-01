
import pytest
from fastapi.testclient import TestClient

import app as resume_app


client = TestClient(resume_app.app)


# Mock AI response
def mock_analyze_resume(resume_text, job_description, request_id):
    return {
        "candidate_name": "John Doe",
        "score": 85,
        "matched_skills": ["Python", "FastAPI"],
        "missing_skills": ["Docker"],
        "reasoning": "Good match for the job requirements.",
        "token_usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150
        },
        "estimated_cost_usd": 0.0
    }


# Test 1: Health endpoint
def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# Test 2: Successful resume analysis
def test_analyze_with_resume_text(monkeypatch):
    monkeypatch.setattr(
        resume_app,
        "analyze_resume",
        mock_analyze_resume
    )

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer with FastAPI experience.",
            "resume_text": "John Doe. Python and FastAPI developer."
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["candidate_name"] == "John Doe"
    assert result["score"] == 85
    assert "Python" in result["matched_skills"]
    assert result["estimated_cost_usd"] == 0.0


# Test 3: Empty job description
def test_empty_job_description():
    response = client.post(
        "/analyze",
        data={
            "job_description": "   ",
            "resume_text": "Python developer"
        }
    )

    assert response.status_code == 422


# Test 4: Missing resume input
def test_missing_resume():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        }
    )

    assert response.status_code == 422


# Test 5: Both resume inputs provided
def test_both_resume_inputs():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer",
            "resume_text": "Python developer"
        },
        files={
            "resume_file": (
                "resume.txt",
                b"Python developer",
                "text/plain"
            )
        }
    )

    assert response.status_code == 422


# Test 6: Unsupported file format
def test_unsupported_file_format():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "resume.docx",
                b"Sample resume",
                "application/octet-stream"
            )
        }
    )

    assert response.status_code == 415


# Test 7: File exceeding 5 MB
def test_large_file():
    large_content = b"A" * (
        resume_app.MAX_FILE_SIZE + 1
    )

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "large_resume.txt",
                large_content,
                "text/plain"
            )
        }
    )

    assert response.status_code == 413


# Test 8: Empty TXT file
def test_empty_txt_file():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "empty.txt",
                b"",
                "text/plain"
            )
        }
    )

    assert response.status_code == 422

# Test 9: Successful TXT file upload
def test_analyze_with_txt_file(monkeypatch):
    monkeypatch.setattr(
        resume_app,
        "analyze_resume",
        mock_analyze_resume
    )

    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer with FastAPI experience."
        },
        files={
            "resume_file": (
                "resume.txt",
                b"John Doe. Python and FastAPI developer.",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "John Doe"


# Test 10: TXT file with invalid UTF-8 encoding
def test_invalid_txt_encoding():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "invalid.txt",
                b"\xff\xfe\xfa",
                "text/plain"
            )
        }
    )

    assert response.status_code == 422
    assert "UTF-8" in response.json()["detail"]


# Test 11: Invalid PDF file
def test_invalid_pdf_file():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer"
        },
        files={
            "resume_file": (
                "invalid.pdf",
                b"This is not a valid PDF file.",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 422
    assert "Could not read" in response.json()["detail"]


# Test 12: Request ID response header
def test_request_id_header():
    response = client.get("/health")

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    assert len(response.headers["X-Request-ID"]) > 0
# Test 13: Model unavailable
def test_model_not_loaded():
    original_tokenizer = resume_app.tokenizer
    original_model = resume_app.model

    try:
        resume_app.tokenizer = None
        resume_app.model = None

        with pytest.raises(resume_app.HTTPException) as exc:
            resume_app.analyze_resume(
                "Python developer",
                "Looking for Python developer",
                "test-request"
            )

        assert exc.value.status_code == 503

    finally:
        resume_app.tokenizer = original_tokenizer
        resume_app.model = original_model
        
# Test 14: Successful AI analysis using mock model
class MockTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, *args, **kwargs):
        import torch
        return {
            "input_ids": torch.tensor([[1, 2, 3]])
        }

    def decode(self, tokens, skip_special_tokens=True):
        return """
        {
            "candidate_name": "John Doe",
            "score": 90,
            "matched_skills": ["Python", "FastAPI", "Python"],
            "missing_skills": ["Docker", "python"],
            "reasoning": "Strong technical match."
        }
        """


class MockModel:
    device = "cpu"

    def generate(self, **kwargs):
        import torch
        return torch.tensor([[1, 2, 3, 4, 5]])


def test_successful_ai_analysis(monkeypatch):
    monkeypatch.setattr(
        resume_app,
        "tokenizer",
        MockTokenizer()
    )

    monkeypatch.setattr(
        resume_app,
        "model",
        MockModel()
    )

    result = resume_app.analyze_resume(
        "John Doe. Python and FastAPI developer.",
        "Looking for Python and FastAPI skills.",
        "test-request"
    )

    assert result["candidate_name"] == "John Doe"
    assert result["score"] == 90
    assert result["matched_skills"] == ["Python", "FastAPI"]
    assert result["missing_skills"] == ["Docker"]
    assert result["estimated_cost_usd"] == 0.0
    assert result["token_usage"]["total_tokens"] == 5

# Test 15: Invalid JSON response and retry handling
class InvalidJSONTokenizer(MockTokenizer):
    def decode(self, tokens, skip_special_tokens=True):
        return "This is not valid JSON"


def test_invalid_json_retry(monkeypatch):
    monkeypatch.setattr(
        resume_app,
        "tokenizer",
        InvalidJSONTokenizer()
    )

    monkeypatch.setattr(
        resume_app,
        "model",
        MockModel()
    )

    with pytest.raises(resume_app.HTTPException) as exc:
        resume_app.analyze_resume(
            "Python developer",
            "Looking for Python developer",
            "test-request"
        )

    assert exc.value.status_code == 502
    assert "invalid response" in exc.value.detail.lower()

# Test 16: Input token limit exceeded
class LargeInputTokenizer(MockTokenizer):
    def apply_chat_template(self, *args, **kwargs):
        import torch
        return {
            "input_ids": torch.ones((1, 6001), dtype=torch.long)
        }


def test_input_token_limit(monkeypatch):
    monkeypatch.setattr(
        resume_app,
        "tokenizer",
        LargeInputTokenizer()
    )

    monkeypatch.setattr(
        resume_app,
        "model",
        MockModel()
    )

    with pytest.raises(resume_app.HTTPException) as exc:
        resume_app.analyze_resume(
            "A very long resume",
            "Python developer",
            "test-request"
        )

    assert exc.value.status_code == 413
    assert "token limit" in exc.value.detail.lower()
