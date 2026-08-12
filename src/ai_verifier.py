import requests
import json


OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_NAME = "llama3.2:3b"


def analyze_news(news_text, sources):

    # =====================================================
    # BUILD EVIDENCE
    # =====================================================

    evidence = ""

    if sources:

        for i, source in enumerate(
            sources,
            1
        ):

            evidence += (
                f"\nSource {i}:\n"
                f"Title: {source.get('title', '')}\n"
                f"Publisher: {source.get('source', '')}\n"
                f"Description: "
                f"{source.get('description', '')}\n"
            )

    else:

        evidence = (
            "No matching live news sources "
            "were found."
        )


    # =====================================================
    # PROMPT
    # =====================================================

    prompt = f"""
You are a careful news verification assistant.

Analyze the following news claim.

NEWS:
{news_text}

LIVE NEWS EVIDENCE:
{evidence}

Important rules:

1. Do not automatically call the news fake just because
   no live source was found.
2. Do not automatically call it real either.
3. If there is supporting evidence, explain it.
4. If there is contradictory evidence, explain it.
5. If evidence is insufficient, say UNVERIFIED.
6. Never invent sources or facts.

Return ONLY valid JSON in this exact format:

{{
    "verdict": "LIKELY REAL",
    "reason": "Short explanation"
}}

The verdict must be exactly one of:

LIKELY REAL
LIKELY FAKE
UNVERIFIED
"""


    # =====================================================
    # OLLAMA REQUEST
    # =====================================================

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "format": "json"
            },
            timeout=120
        )


        if response.status_code != 200:

            return {
                "status": "ERROR",
                "verdict": "UNVERIFIED",
                "reason": (
                    f"Ollama error "
                    f"{response.status_code}: "
                    f"{response.text}"
                )
            }


        data = response.json()

        raw_response = data.get(
            "response",
            ""
        )


        if not raw_response:

            return {
                "status": "ERROR",
                "verdict": "UNVERIFIED",
                "reason": "Ollama returned an empty response."
            }


        # =================================================
        # PARSE JSON
        # =================================================

        try:

            result = json.loads(
                raw_response
            )

        except json.JSONDecodeError:

            return {
                "status": "ERROR",
                "verdict": "UNVERIFIED",
                "reason": raw_response
            }


        verdict = result.get(
            "verdict",
            "UNVERIFIED"
        )

        reason = result.get(
            "reason",
            "No explanation provided."
        )


        # Safety validation

        allowed = [
            "LIKELY REAL",
            "LIKELY FAKE",
            "UNVERIFIED"
        ]

        if verdict not in allowed:

            verdict = "UNVERIFIED"


        return {
            "status": "SUCCESS",
            "verdict": verdict,
            "reason": reason
        }


    except requests.exceptions.ConnectionError:

        return {
            "status": "ERROR",
            "verdict": "UNVERIFIED",
            "reason": (
                "Ollama is not running. "
                "Start Ollama and try again."
            )
        }


    except requests.exceptions.Timeout:

        return {
            "status": "ERROR",
            "verdict": "UNVERIFIED",
            "reason": (
                "Ollama took too long to respond."
            )
        }


    except Exception as e:

        return {
            "status": "ERROR",
            "verdict": "UNVERIFIED",
            "reason": str(e)
        }