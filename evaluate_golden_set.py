
import json
import csv
from pathlib import Path
from fastapi.testclient import TestClient

from app import app


BASE_DIR = Path(__file__).parent
RESUME_DIR = BASE_DIR / "resumes"
GOLDEN_FILE = BASE_DIR / "golden_test_set.json"
OUTPUT_FILE = BASE_DIR / "golden_evaluation_results.csv"


def normalize(skill):
    return skill.strip().lower()


def calculate_metrics(expected, predicted):
    expected_set = {normalize(s) for s in expected}
    predicted_set = {normalize(s) for s in predicted}

    true_positive = len(expected_set & predicted_set)
    false_positive = len(predicted_set - expected_set)
    false_negative = len(expected_set - predicted_set)

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1, true_positive, false_positive, false_negative


def main():
    with open(GOLDEN_FILE, "r", encoding="utf-8-sig") as file:
        golden_data = json.load(file)

    job_description = golden_data["job_description"]
    results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    print("Starting golden test evaluation...")
    print("Loading local Qwen model through FastAPI...")

    with TestClient(app) as client:
        for resume in golden_data["resumes"]:
            filename = resume["filename"]
            resume_path = RESUME_DIR / filename

            print(f"\nEvaluating: {filename}")

            if not resume_path.exists():
                print("Resume file not found. Skipping.")
                continue

            with open(resume_path, "rb") as file:
                response = client.post(
                    "/analyze",
                    data={"job_description": job_description},
                    files={
                        "resume_file": (
                            filename,
                            file,
                            "application/pdf"
                            if filename.endswith(".pdf")
                            else "text/plain"
                        )
                    }
                )

            if response.status_code != 200:
                print("API Error:", response.status_code, response.text)
                continue

            prediction = response.json()

            expected = resume["expected_matched_skills"]
            predicted = prediction.get("matched_skills", [])

            precision, recall, f1, tp, fp, fn = calculate_metrics(
                expected, predicted
            )

            total_tp += tp
            total_fp += fp
            total_fn += fn

            results.append({
                "filename": filename,
                "candidate_name": resume["candidate_name"],
                "predicted_candidate": prediction.get("candidate_name"),
                "expected_skills": ", ".join(expected),
                "predicted_skills": ", ".join(predicted),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4)
            })

            print("Candidate:", prediction.get("candidate_name"))
            print("Expected skills:", expected)
            print("Predicted skills:", predicted)
            print(f"Precision: {precision:.2%}")
            print(f"Recall: {recall:.2%}")
            print(f"F1-score: {f1:.2%}")

    overall_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    overall_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    overall_f1 = (
        2 * overall_precision * overall_recall
        / (overall_precision + overall_recall)
        if overall_precision + overall_recall else 0
    )

    if results:
        with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print("\n========== OVERALL RESULTS ==========")
    print("Successfully evaluated:", len(results), "resumes")
    print(f"Overall Precision: {overall_precision:.2%}")
    print(f"Overall Recall:    {overall_recall:.2%}")
    print(f"Overall F1-score:  {overall_f1:.2%}")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
