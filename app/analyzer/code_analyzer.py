import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from google import genai as google_genai
from app.core.config import settings

client = google_genai.Client(api_key=settings.GEMINI_API_KEY)


ANALYSIS_PROMPT = """
You are a senior software engineer reviewing a pull request diff.
Analyze the following code diff and return ONLY a JSON object.
No explanation, no markdown, no backticks. Raw JSON only.

Analyze for:
1. Security issues (hardcoded secrets, SQL injection, unsafe inputs)
2. Breaking changes (removed functions, changed APIs, deleted files)
3. Test coverage (are new functions tested?)
4. Code quality (obvious bugs, bad patterns, deprecated usage)

Return exactly this JSON structure:
{{
    "security": {{
        "status": "ok" or "warning",
        "issues": ["issue1", "issue2"] or []
    }},
    "breaking_changes": {{
        "status": "ok" or "warning",
        "issues": ["issue1", "issue2"] or []
    }},
    "test_coverage": {{
        "status": "ok" or "warning",
        "issues": ["issue1", "issue2"] or []
    }},
    "code_quality": {{
        "status": "ok" or "warning",
        "issues": ["issue1", "issue2"] or []
    }},
    "summary": "one line summary of the overall risk"
}}

Code diff to analyze:
{diff}
"""


class CodeAnalyzer:

   def analyze(self, diff: str) -> dict:
    if not diff or len(diff.strip()) == 0:
        return self._empty_result("No diff available")

    trimmed_diff = diff[:4000] if len(diff) > 4000 else diff

    try:
        prompt   = ANALYSIS_PROMPT.format(diff=trimmed_diff)
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        text = response.candidates[0].content.parts[0].text.strip()

        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]

        result = json.loads(text)
        return result

    except Exception as e:
        return self._empty_result(f"Analysis failed: {str(e)}")

    def _empty_result(self, reason: str) -> dict:
        return {
            "security"        : {"status": "ok", "issues": []},
            "breaking_changes": {"status": "ok", "issues": []},
            "test_coverage"   : {"status": "ok", "issues": []},
            "code_quality"    : {"status": "ok", "issues": []},
            "summary"         : reason
        }


analyzer = CodeAnalyzer()