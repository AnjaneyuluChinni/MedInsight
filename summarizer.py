import os

import google.generativeai as genai
from dotenv import load_dotenv

from prompts import SUMMARY_PROMPT


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _get_model():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to the .env file.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def summarize_report(report_text):
    prompt = SUMMARY_PROMPT.format(report=report_text)
    response = _get_model().generate_content(prompt)
    return response.text