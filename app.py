import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from resume_analyzer import clean_text


# ==============================
# CONFIGURATION
# ==============================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
MAX_INPUT_TOKENS = 6000
MAX_OUTPUT_TOKENS = 300
LLM_TIMEOUT_SECONDS = 120
MAX_RETRIES = 3

# Local model inference does not make paid API calls.
MAX_COST_USD = 0.0


# ==============================
# LOGGING
# ==============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("resume_analyzer")


# ==============================
# PYDANTIC RESPONSE SCHEMA
# ==============================

class AnalysisResult(BaseModel):
    candidate_name: Optional[str] = None
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str
    token_usage: dict
    estimated_cost_usd: float


# ==============================
# LOAD MODEL ONCE AT STARTUP
# ==============================

tokenizer = None
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model

    logger.info("Loading local Qwen model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    model.eval()
    logger.info("Qwen model loaded successfully.")

    try:
        yield
    finally:
        model = None
        tokenizer = None
        logger.info("Qwen model resources released.")


# ==============================
# FASTAPI APPLICATION
# ==============================

app = FastAPI(
    title="AI Resume Analyzer API",
    description="Analyze resumes against job descriptions using local Qwen.",
    version="1.0.0",
    lifespan=lifespan
)


# ==============================
# REQUEST LOGGING MIDDLEWARE
# ==============================

@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    logger.info(
        f"Request started: {request_id} | "
        f"{request.method} {request.url.path}"
    )

    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        logger.info(
            f"Request completed: {request_id} | "
            f"Status: {response.status_code}"
        )
        return response

    except Exception:
        logger.exception(f"Request failed: {request_id}")
        raise


# ==============================
# HEALTH CHECK
# ==============================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "model_loaded": model is not None
    }


# ==============================
# RESUME ANALYSIS FUNCTION
# ==============================

def analyze_resume(
    resume_text: str,
    job_description: str,
    request_id: str
):
    if tokenizer is None or model is None:
        raise HTTPException(
            status_code=503,
            detail="The AI model is not loaded. Please try again shortly."
        )

    messages = [
        {
            "role": "system",
           
"content": """
You are a strict resume evaluation system.

Compare the resume with the job description using ONLY evidence
from the resume.

Return ONLY one valid JSON object with these fields:
{
  "candidate_name": "string or null",
  "score": 75,
  "matched_skills": [],
  "missing_skills": [],
  "reasoning": "Brief explanation"
}

STRICT RULES:

1. Copy the candidate's name exactly as written in the resume.
   Do not correct, change, or guess the spelling.

2. A skill can be included in matched_skills ONLY when
   there is clear evidence of that skill in the resume.

3. The job description is used to identify requirements.
   It is NOT evidence that the candidate possesses a skill.

4. Never assume that a candidate has a skill simply because
   it appears in the job description.

5. If a required skill is not explicitly supported by the
   resume, include it in missing_skills.

6. Do not include preferred skills in missing_skills.

7. Use only short skill names. Do not add responsibilities,
   descriptions, or unrelated technologies.

8. Keep reasoning to a maximum of 15 words.

9. Return valid JSON only. No Markdown or extra text.
"""

        },
        {
            "role": "user",
            "content": f"""
RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}
"""
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    input_tokens = inputs["input_ids"].shape[1]

    if input_tokens > MAX_INPUT_TOKENS:
        raise HTTPException(
            status_code=413,
            detail="Resume and job description exceed the token limit."
        )

    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                f"Request {request_id}: LLM attempt {attempt}"
            )

            start_time = time.monotonic()

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_OUTPUT_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    max_time=LLM_TIMEOUT_SECONDS
                )

            elapsed = time.monotonic() - start_time

            if elapsed >= LLM_TIMEOUT_SECONDS:
                raise TimeoutError("LLM generation timed out.")

            generated_tokens = outputs.shape[1] - input_tokens

            generated_text = tokenizer.decode(
                outputs[0][input_tokens:],
                skip_special_tokens=True
            ).strip()
            
            start = generated_text.find("{")
            end = generated_text.rfind("}")

            if start == -1 or end == -1 or end < start:
                raise json.JSONDecodeError(
                    "Invalid JSON returned by model.",
                    generated_text,
                    0
                )

            result = json.loads(generated_text[start:end + 1])

            if not isinstance(result, dict):
                raise json.JSONDecodeError(
                    "The model response must be a JSON object.",
                    generated_text,
                    0
                )

                       # Clean predicted matched skills
            matched = list(dict.fromkeys(
                skill.strip()
                for skill in result.get("matched_skills", [])
                if isinstance(skill, str) and skill.strip()
            ))

            # Clean predicted missing skills
            missing = list(dict.fromkeys(
                skill.strip()
                for skill in result.get("missing_skills", [])
                if isinstance(skill, str) and skill.strip()
            ))

            # Validate matched skills against actual resume text
            resume_lower = resume_text.lower()
            validated_matched = []

            for skill in matched:
                skill_lower = skill.lower()

                if skill_lower == "django or fastapi":
                    if "django" in resume_lower or "fastapi" in resume_lower:
                        validated_matched.append(skill)
                elif skill_lower in resume_lower:
                    validated_matched.append(skill)

            matched = validated_matched

            matched_normalized = {
                skill.lower() for skill in matched
            }

            missing = [
                skill for skill in missing
                if skill.lower() not in matched_normalized
            ]

            result["matched_skills"] = matched
            result["missing_skills"] = missing

            result["token_usage"] = {
                "input_tokens": input_tokens,
                "output_tokens": generated_tokens,
                "total_tokens": input_tokens + generated_tokens
            }
            result["estimated_cost_usd"] = MAX_COST_USD

            validated = AnalysisResult.model_validate(result)

            logger.info(
                f"Request {request_id}: Analysis successful"
            )
            return validated.model_dump()

        except TimeoutError:
            logger.warning(
                f"Request {request_id}: Timeout on attempt {attempt}"
            )

            if attempt == MAX_RETRIES:
                raise HTTPException(
                    status_code=503,
                    detail="The AI service timed out. Please try again."
                )

        except json.JSONDecodeError:
            logger.warning(
                f"Request {request_id}: Invalid JSON on attempt {attempt}"
            )

            if attempt == MAX_RETRIES:
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "The AI model returned an invalid response. "
                        "Please try again."
                    )
                )

        except Exception as error:
            logger.exception(
                f"Request {request_id}: LLM error on attempt {attempt}"
            )

            if "rate limit" in str(error).lower():
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "The AI service is temporarily busy. "
                        "Please try again later."
                    )
                )

            if attempt == MAX_RETRIES:
                raise HTTPException(
                    status_code=502,
                    detail="The AI service could not process your request."
                )

    raise HTTPException(
        status_code=502,
        detail="The AI service could not complete the analysis."
    )


# ==============================
# POST /analyze
# ==============================

@app.post("/analyze", response_model=AnalysisResult)
async def analyze(
    request: Request,
    job_description: str = Form(...),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None)
):
    if not job_description.strip():
        raise HTTPException(
            status_code=422,
            detail="Job description cannot be empty."
        )

    has_resume_text = bool(resume_text and resume_text.strip())
    has_resume_file = (
        resume_file is not None
        and bool(resume_file.filename)
    )

    if has_resume_text == has_resume_file:
        raise HTTPException(
            status_code=422,
            detail="Provide either resume_text or resume_file, not both."
        )

    if resume_file is not None:
        filename = resume_file.filename or ""

        if Path(filename).suffix.lower() not in [".pdf", ".txt"]:
            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are supported."
            )

        content = await resume_file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Resume file exceeds the 5 MB size limit."
            )

        try:
            if filename.lower().endswith(".pdf"):
                import pymupdf

                with pymupdf.open(
                    stream=content,
                    filetype="pdf"
                ) as document:
                    extracted_text = "\n".join(
                        page.get_text() for page in document
                    )

                if not extracted_text.strip():
                    raise HTTPException(
                        status_code=422,
                        detail="No readable text found in PDF."
                    )

                resume_text = clean_text(extracted_text)

            else:
                resume_text = clean_text(
                    content.decode("utf-8")
                )

        except UnicodeDecodeError:
            raise HTTPException(
                status_code=422,
                detail="TXT file must use UTF-8 encoding."
            )

        except HTTPException:
            raise

        except Exception:
            logger.exception("Could not read uploaded resume.")
            raise HTTPException(
                status_code=422,
                detail="Could not read the uploaded resume."
            )

    if not resume_text or not resume_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Resume text cannot be empty."
        )

    return analyze_resume(
        resume_text,
        job_description,
        request.state.request_id
    )


# ==============================
# RUN APPLICATION
# ==============================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
