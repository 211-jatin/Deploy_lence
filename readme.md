# DeployLens 🔍

**AI-powered pre-deployment risk assessment for pull requests.**

DeployLens analyzes GitHub pull request metadata and code diffs to predict deployment risk before code reaches production, combining a custom-trained PyTorch model with LLM-based code analysis.

---

## What It Does

1. Receives GitHub pull request webhook events (tunneled locally via ngrok)
2. Extracts risk features from the PR metadata
3. Scores the PR using **RiskNet**, a custom-trained PyTorch neural network
4. Analyzes the code diff using **Gemini 2.0 Flash** for security concerns, breaking changes, test coverage, and code quality
5. Outputs a unified terminal report with a risk score, risk level, and recommended action

---

## Input Features

| Feature | Description |
|---|---|
| `lines_added` | Number of lines added in the PR |
| `lines_removed` | Number of lines removed in the PR |
| `files_changed` | Number of files touched |
| `test_coverage_delta` | Change in test coverage, bounded to `[-1.0, 1.0]` |
| `deployment_hour` | Hour of day the deployment would occur |

---

## Model

**RiskNet** — a PyTorch neural network trained on real pull requests from `django/django`. Reached 100% test accuracy on a balanced dataset (class imbalance addressed via oversampling).

---

## Output

```json
{
  "risk_score": 0.42,
  "risk_level": "MEDIUM",
  "action": "CANARY_DEPLOY",
  "confidence": 0.88
}
```

### Decision Logic

| Risk Score | Level | Action |
|---|---|---|
| `< 0.3` | LOW | `AUTO_DEPLOY` |
| `0.3 – 0.7` | MEDIUM | `CANARY_DEPLOY` |
| `≥ 0.7` | HIGH | `HOLD_FOR_REVIEW` |

---

## Tech Stack

- **Backend:** Python, FastAPI
- **ML:** PyTorch
- **Validation/Config:** Pydantic (pydantic-settings)
- **GitHub Integration:** PyGithub, GitHub Webhooks
- **LLM:** Gemini 2.0 Flash (`google.genai`)
- **Local Tunneling:** ngrok

---

## Design Notes

- `risknet.py` (model definition) is kept separate from `predictor.py` (inference logic), following single responsibility principle.
- Risk thresholds are kept in config rather than hardcoded into logic.
- PR merge status is checked via `pr.merged_at is None` rather than `pr.merged`, avoiding unnecessary GitHub API calls.
- A root-level `run.py` serves as the entry point, resolving module import issues.

---

## Status

Functionally complete and demo-tested end-to-end across multiple real pull requests.
