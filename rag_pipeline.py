import os
import re

import google.generativeai as genai
from dotenv import load_dotenv

from prompts import RAG_PROMPT


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _get_model():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to the .env file.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def _is_diagnosis_question(question):
    normalized_question = question.lower()
    diagnosis_terms = {
        "diagnosis",
        "diagnoses",
        "diagnosed",
        "disease",
        "condition",
        "problem",
        "assessment",
        "impression",
    }
    return any(term in normalized_question for term in diagnosis_terms)


def _split_sentences(text):
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def _extract_diagnosis_from_report(report_text):
    diagnosis_patterns = [
        r"primary issue is ([^.\n]+)",
        r"primary diagnosis is ([^.\n]+)",
        r"diagnosis is ([^.\n]+)",
        r"diagnosed with ([^.\n]+)",
        r"consistent with ([^.\n]+)",
        r"suggests? ([^.\n]+)",
        r"suspicious for ([^.\n]+)",
        r"concern(?:ing)? for ([^.\n]+)",
    ]

    findings = []
    seen = set()

    for sentence in _split_sentences(report_text):
        lowered_sentence = sentence.lower()

        for pattern in diagnosis_patterns:
            match = re.search(pattern, lowered_sentence)
            if not match:
                continue

            diagnosis_text = match.group(1).strip(" .,:;-")
            if not diagnosis_text or diagnosis_text in seen:
                continue

            seen.add(diagnosis_text)
            findings.append(diagnosis_text)

        if any(keyword in lowered_sentence for keyword in {"diagnosis", "assessment", "impression"}):
            cleaned_sentence = sentence.strip()
            normalized_sentence = cleaned_sentence.lower()
            if normalized_sentence not in seen:
                seen.add(normalized_sentence)
                findings.append(cleaned_sentence)

    if not findings:
        return None

    primary_finding = findings[0]
    secondary_findings = findings[1:4]

    if not secondary_findings:
        return f"The report indicates the diagnosis is {primary_finding}."

    return (
        f"The report indicates the primary diagnosis is {primary_finding}. "
        f"Other possible or related diagnoses mentioned are: {', '.join(secondary_findings)}."
    )


def generate_answer(context_chunks, question, report_text=None):
    if report_text and _is_diagnosis_question(question):
        diagnosis_answer = _extract_diagnosis_from_report(report_text)
        if diagnosis_answer:
            return diagnosis_answer

    context_sections = []

    if context_chunks:
        context_sections.append("Retrieved report excerpts:\n" + "\n\n".join(context_chunks))

    if report_text:
        context_sections.append("Full medical report:\n" + report_text)

    context = "\n\n".join(context_sections)
    prompt = RAG_PROMPT.format(context=context, question=question)
    response = _get_model().generate_content(prompt)
    return response.text