import sys
import hmac
import hashlib
import json
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, Request, HTTPException, Header

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.models.predictor import predictor
from app.analyzer.code_analyzer import analyzer
from app.core.config import settings
from github import Github, Auth

webhook_router = APIRouter(prefix="/webhook", tags=["webhook"])


def verify_signature(payload: bytes, signature: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(
        secret.encode(), payload, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def fetch_pr_diff(repo_name: str, pr_number: int) -> str:
    try:
        auth   = Auth.Token(settings.GITHUB_TOKEN)
        client = Github(auth=auth)
        repo   = client.get_repo(repo_name)
        pr     = repo.get_pull(pr_number)
        
        diff_text = []
        for file in pr.get_files():
            if file.patch:
                diff_text.append(f"File: {file.filename}\n{file.patch}")
        
        return "\n\n".join(diff_text)
    except Exception as e:
        return ""


def extract_pr_features(pr_data: dict) -> dict:
    merged_at = pr_data.get("merged_at")
    hour      = datetime.fromisoformat(
        merged_at.replace("Z", "+00:00")
    ).hour if merged_at else datetime.now().hour

    additions     = pr_data.get("additions", 0)
    deletions     = pr_data.get("deletions", 0)
    changed_files = pr_data.get("changed_files", 0)
    size          = additions + deletions

    if size < 50:
        coverage_delta = 0.05
    elif size < 200:
        coverage_delta = 0.0
    else:
        coverage_delta = -0.08

    return {
        "lines_added"         : additions,
        "lines_removed"       : deletions,
        "files_changed"       : changed_files,
        "test_coverage_delta" : coverage_delta,
        "deployment_hour"     : hour
    }


def print_full_report(pr_data: dict, features: dict,
                      risk: dict, analysis: dict):

    def status_icon(s): return "✓" if s == "ok" else "⚠"

    print("\n" + "="*52)
    print(f"  NEW PR — DeployLens Full Assessment")
    print("="*52)
    print(f"  PR Title   : {pr_data.get('title', 'N/A')}")
    print(f"  PR Number  : #{pr_data.get('number', 'N/A')}")
    print(f"  Author     : {pr_data.get('user', {}).get('login', 'N/A')}")
    print("─"*52)
    print(f"  RISKNET SCORE")
    print(f"  Risk Score : {risk['risk_score']}")
    print(f"  Risk Level : {risk['risk_level']}")
    print(f"  Action     : {risk['action']}")
    print(f"  Confidence : {risk['confidence']}")
    print("─"*52)
    print(f"  CODE ANALYSIS")
    print(f"  Security   : {status_icon(analysis['security']['status'])} "
          + (", ".join(analysis['security']['issues'])
             or "No issues found"))
    print(f"  Breaking   : {status_icon(analysis['breaking_changes']['status'])} "
          + (", ".join(analysis['breaking_changes']['issues'])
             or "No breaking changes"))
    print(f"  Tests      : {status_icon(analysis['test_coverage']['status'])} "
          + (", ".join(analysis['test_coverage']['issues'])
             or "Coverage looks good"))
    print(f"  Quality    : {status_icon(analysis['code_quality']['status'])} "
          + (", ".join(analysis['code_quality']['issues'])
             or "Code looks clean"))
    print("─"*52)

    # Final verdict combines both scores
    has_warnings = any(
        analysis[k]['status'] == 'warning'
        for k in ['security', 'breaking_changes',
                  'test_coverage', 'code_quality']
    )

    final_action = risk['action']
    if has_warnings and risk['risk_level'] != 'HIGH':
        final_action = "CANARY_DEPLOY"
    if analysis['security']['status'] == 'warning':
        final_action = "HOLD_FOR_REVIEW"

    print(f"  FINAL VERDICT")
    print(f"  Decision   : {final_action}")
    print(f"  Summary    : {analysis['summary']}")
    print("="*52 + "\n")


@webhook_router.post("/github")
async def github_webhook(
    request             : Request,
    x_github_event      : str = Header(None),
    x_hub_signature_256 : str = Header(None)
):
    payload = await request.body()
    secret  = settings.WEBHOOK_SECRET

    if secret and x_hub_signature_256:
        if not verify_signature(payload, x_hub_signature_256, secret):
            raise HTTPException(status_code=401, detail="Invalid signature")

    data   = json.loads(payload)
    action = data.get("action")

    if x_github_event != "pull_request":
        return {"status": "ignored", "reason": "not a PR event"}

    if action not in ("opened", "synchronize", "reopened"):
        return {"status": "ignored", "reason": f"action '{action}' not tracked"}

    pr_data    = data.get("pull_request", {})
    repo_name  = data.get("repository", {}).get("full_name", "")
    pr_number  = pr_data.get("number", 0)

    features   = extract_pr_features(pr_data)
    risk       = predictor.predict(features)

    print(f"\n  Analyzing code diff for PR #{pr_number}...")
    diff       = fetch_pr_diff(repo_name, pr_number)
    analysis   = analyzer.analyze(diff)

    print_full_report(pr_data, features, risk, analysis)

    return {
        "status"   : "processed",
        "risk"     : risk,
        "analysis" : analysis
    }