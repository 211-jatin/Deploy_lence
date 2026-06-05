import os
import time
import numpy as np
from github import Github, Auth


class GitHubDataCollector:

    def __init__(self):
        
        self.token = "token_here"

        auth = Auth.Token(self.token)
        self.client = Github(auth=auth)

        self.repos = [
            "facebook/react",
            "django/django",
            "microsoft/vscode"
        ]

        self.max_prs = 300
        self.delay = 0.2

    def extract_features(self, pr):
        try:
            lines_added = pr.additions
            lines_removed = pr.deletions
            files_changed = pr.changed_files
            size = lines_added + lines_removed

            if size < 50:
                coverage_delta = np.random.uniform(0.01, 0.1)
            elif size < 200:
                coverage_delta = np.random.uniform(-0.02, 0.02)
            else:
                coverage_delta = np.random.uniform(-0.15, -0.03)

            hour = pr.merged_at.hour if pr.merged_at else 12

            return [lines_added, lines_removed,
                    files_changed, coverage_delta, hour]

        except Exception as e:
            print(f"Skipping PR #{pr.number}: {e}")
            return None

    def compute_risk_label(self, features):
        lines_added, lines_removed, files_changed, coverage_delta, hour = features

        score = 0.0

        size = lines_added + lines_removed
        if size > 500:
            score += 0.4
        elif size > 200:
            score += 0.2

        if files_changed > 20:
            score += 0.3
        elif files_changed > 10:
            score += 0.15

        if coverage_delta < -0.1:
            score += 0.4
        elif coverage_delta < -0.03:
            score += 0.2

        if hour >= 22 or hour <= 3:
            score += 0.2

        return min(score, 1.0)

    def fetch_repo_data(self, repo_name):
        X, y = [], []

        repo = self.client.get_repo(repo_name)
        prs = repo.get_pulls(state='closed', sort='updated', direction='desc')

        count = 0
        for pr in prs:
            if count >= self.max_prs:
                break

            if pr.merged_at is None:
                continue

            features = self.extract_features(pr)

            if not features:   
                continue

            label = self.compute_risk_label(features)

            X.append(features)
            y.append(label)

            count += 1
            time.sleep(self.delay)

        return X, y

    def print_summary(self, y):
        y = np.array(y)
        low = np.sum(y < 0.3)
        medium = np.sum((y >= 0.3) & (y < 0.7))
        high = np.sum(y >= 0.7)
        total = len(y)

        print("\n--- Dataset Distribution ---")
        print(f"LOW    (score < 0.3)  : {low}  samples ({100*low/total:.1f}%)")
        print(f"MEDIUM (0.3 - 0.7)   : {medium} samples ({100*medium/total:.1f}%)")
        print(f"HIGH   (score > 0.7)  : {high}  samples ({100*high/total:.1f}%)")
        print(f"TOTAL                 : {total} samples")

    def generate_dataset(self):
        all_X, all_y = [], []

        print("Starting GitHub data collection...\n")

        for repo in self.repos:
            X, y = self.fetch_repo_data(repo)
            all_X.extend(X)
            all_y.extend(y)

        if len(all_X) == 0:
            raise ValueError("No data collected. Check your token and API limits.")

        self.print_summary(all_y)

        X = np.array(all_X, dtype=np.float32)
        y = np.array(all_y, dtype=np.float32).reshape(-1, 1)

        return X, y

    def save_dataset(self, X, y, path="data"):
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "X.npy"), X)
        np.save(os.path.join(path, "y.npy"), y)

        print(f"\nDataset saved to '{path}/' as X.npy and y.npy")


if __name__ == "__main__":
    collector = GitHubDataCollector()
    X, y = collector.generate_dataset()
    collector.save_dataset(X, y)