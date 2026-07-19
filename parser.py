import os
import json
import time
import random
import logging
import threading
import queue
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

_log_queue = queue.Queue()
_LOG_FORMAT = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


class _QueueHandler(logging.Handler):
    def emit(self, record):
        _log_queue.put(self.format(record))


log = logging.getLogger("parser")
log.addHandler(_QueueHandler())
log.handlers[0].setFormatter(_LOG_FORMAT)
log.propagate = False


def flush_logs():
    while not _log_queue.empty():
        print(_log_queue.get_nowait())

DEFAULT_REPOS = [
    ("electron", "electron"),
    ("yargs", "yargs"),
    ("istanbuljs", "istanbuljs"),
    ("fastify", "fastify"),
    ("jenkins-x", "jx"),
]

OUT = "commits.jsonl"
PROGRESS_FILE = "progress.json"

TOKEN = os.getenv("GITHUB_TOKEN")
SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/vnd.github+json"})
if TOKEN:
    SESSION.headers["Authorization"] = f"Bearer {TOKEN}"

MAX_RETRIES = 8
BASE_DELAY = 2

_session_lock = threading.Lock()


def load_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            log.warning("progress file corrupt, starting fresh")
    return {}


def save_progress(progress):
    tmp = PROGRESS_FILE + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(progress, f)
        os.replace(tmp, PROGRESS_FILE)
    except OSError as e:
        log.error("failed to save progress: %s", e)


def github_get(url, params=None):
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with _session_lock:
                r = SESSION.get(url, params=params, timeout=30)

            if r.status_code == 200:
                try:
                    return r.json()
                except (json.JSONDecodeError, requests.ContentDecodingError) as e:
                    log.warning("bad JSON on %s (attempt %d): %s", url, attempt, e)
                    last_err = e
                    _backoff(attempt, r)
                    continue

            if r.status_code in (429, 403):
                retry_after = _parse_retry_after(r)
                if retry_after:
                    log.warning("retry-after %ss on %s", retry_after, url)
                    time.sleep(retry_after)
                    continue
                log.warning("rate limited on %s, attempt %d", url, attempt)
                _backoff(attempt, r)
                continue

            if 500 <= r.status_code < 600:
                log.warning("server %d on %s (attempt %d)", r.status_code, url, attempt)
                _backoff(attempt, r)
                continue

            log.error("unexpected %d on %s: %s", r.status_code, url, r.text[:200])
            r.raise_for_status()

        except (requests.ConnectionError, requests.Timeout) as e:
            log.warning("network error on %s (attempt %d): %s", url, attempt, e)
            last_err = e
            _backoff(attempt)

    log.error("gave up on %s after %d attempts", url, MAX_RETRIES)
    if last_err:
        raise last_err
    return None


def _parse_retry_after(r):
    val = r.headers.get("Retry-After")
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    return 0


def _backoff(attempt, response=None):
    if response is not None and response.status_code in (429, 403):
        delay = _parse_retry_after(response)
        if delay:
            time.sleep(delay)
            return
    delay = BASE_DELAY * (2 ** (attempt - 1)) + random.uniform(0, 1)
    log.info("backoff %.1fs (attempt %d/%d)", delay, attempt, MAX_RETRIES)
    time.sleep(delay)


def safe_get_commit_info(c):
    commit = c.get("commit") or {}
    author = commit.get("author") or {}
    return {
        "sha": c.get("sha") or "",
        "message": commit.get("message") or "",
        "author": author,
        "committer": commit.get("committer") or {},
    }


def safe_get_file_info(f):
    if not isinstance(f, dict):
        return None
    return {
        "filename": f.get("filename", ""),
        "status": f.get("status", ""),
        "additions": f.get("additions", 0),
        "deletions": f.get("deletions", 0),
        "changes": f.get("changes", 0),
    }


class Scraper:
    def __init__(self):
        self.progress = load_progress()
        self.file_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.repos = []
        self.paused = False
        self._skip_flag = threading.Event()
        self._stop_flag = threading.Event()
        self._workers = {}
        self._done = set()

    def add_repo(self, owner, repo):
        with self.state_lock:
            key = (owner, repo)
            if key not in self._done and key not in self._workers:
                self.repos.append(key)
                return True
            return False

    def remove_repo(self, owner, repo):
        with self.state_lock:
            key = (owner, repo)
            if key in self._workers:
                log.warning("can't remove %s/%s — currently scraping", owner, repo)
                return False
            if key in self.repos:
                self.repos.remove(key)
                return True
            self._done.discard(key)
            return True

    def skip(self, owner, repo):
        self._skip_flag.set()

    def stop(self):
        self._stop_flag.set()

    def list_repos(self):
        lines = []
        with self.state_lock:
            for owner, repo in self.repos:
                tag = " queued"
                if (owner, repo) in self._workers:
                    tag = " running"
                lines.append(f"  {owner:>20}/{repo:<20} {tag}")
            for owner, repo in sorted(self._done):
                lines.append(f"  {owner:>20}/{repo:<20} done")
        return "\n".join(lines)

    def status(self):
        with self.state_lock:
            total_shas = 0
            for v in self.progress.values():
                total_shas += len(v.get("done_shas", []))
            running = len(self._workers)
            queued = len(self.repos)
            done = len(self._done)
        return f"commits: {total_shas}  running: {running}  queued: {queued}  done: {done}"

    def _collect_repo(self, owner, repo):
        repo_key = f"{owner}/{repo}"
        done_shas = set(self.progress.get(repo_key, {}).get("done_shas", []))

        log.info(">>> %s started", repo_key)
        self._skip_flag.clear()

        page = 1
        empty_pages = 0

        while not self._stop_flag.is_set():
            if self._skip_flag.is_set():
                log.info(">>> %s skipped", repo_key)
                break

            with self.state_lock:
                if self.paused:
                    time.sleep(0.5)
                    continue

            commits = github_get(
                f"https://api.github.com/repos/{owner}/{repo}/commits",
                {"per_page": 100, "page": page},
            )

            if not commits:
                break

            if not isinstance(commits, list):
                log.warning("unexpected response shape on page %d: %s", page, type(commits))
                break

            if len(commits) == 0:
                empty_pages += 1
                if empty_pages >= 3:
                    log.warning("3 empty pages in a row, stopping %s", repo_key)
                    break
                page += 1
                continue
            empty_pages = 0

            for c in commits:
                if self._skip_flag.is_set() or self._stop_flag.is_set():
                    break

                info = safe_get_commit_info(c)
                sha = info["sha"]
                if not sha:
                    continue

                if sha in done_shas:
                    continue

                log.info("%s %s", sha[:8], info["message"].split("\n")[0])

                details = github_get(
                    f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}"
                )

                if details is None:
                    log.warning("skipping %s after retries exhausted", sha[:8])
                    done_shas.add(sha)
                    continue

                item = {
                    "repo": repo_key,
                    "sha": sha,
                    "message": info["message"],
                    "author": info["author"],
                    "committer": info["committer"],
                    "files": [
                        sf for f in (details.get("files") or [])
                        if (sf := safe_get_file_info(f)) is not None
                    ],
                    "stats": details.get("stats") or {},
                }

                with self.file_lock:
                    with open(OUT, "a", encoding="utf-8") as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        f.flush()

                done_shas.add(sha)

            self.progress.setdefault(repo_key, {})["done_shas"] = list(done_shas)
            save_progress(self.progress)
            page += 1

        with self.state_lock:
            self._workers.pop((owner, repo), None)
            self._done.add((owner, repo))
        log.info(">>> %s finished", repo_key)

    def run(self):
        threads = []
        while not self._stop_flag.is_set():
            with self.state_lock:
                ready = [r for r in self.repos if r not in self._workers and r not in self._done]

            for owner, repo in ready:
                t = threading.Thread(target=self._collect_repo, args=(owner, repo), daemon=True)
                with self.state_lock:
                    self._workers[(owner, repo)] = t
                t.start()
                threads.append(t)

            time.sleep(1)

        for t in threads:
            t.join(timeout=5)


def repl(scraper):
    print("parser REPL — type help for commands")
    scraper_thread = threading.Thread(target=scraper.run, daemon=True)
    scraper_thread.start()

    while True:
        flush_logs()
        try:
            cmd = input("> ").strip()
        except EOFError:
            break

        if not cmd:
            continue

        parts = cmd.split()
        action = parts[0].lower()

        if action in ("quit", "q", "exit"):
            scraper.stop()
            print("saving progress...")
            break

        elif action == "help":
            print(
                "Commands:\n"
                "  add <owner/repo>       add repository to scrape\n"
                "  remove <owner/repo>    remove repository from queue\n"
                "  list                   show all repositories with status\n"
                "  status                 show scraping progress\n"
                "  skip                   skip current repository\n"
                "  pause                  pause all scraping\n"
                "  resume                 resume scraping\n"
                "  quit                   save progress and exit"
            )

        elif action == "add":
            if len(parts) < 2 or "/" not in parts[1]:
                print("usage: add owner/repo")
                continue
            owner, repo = parts[1].split("/", 1)
            if scraper.add_repo(owner, repo):
                print(f"added {owner}/{repo}")
            else:
                print(f"{owner}/{repo} already in queue or done")

        elif action == "remove":
            if len(parts) < 2 or "/" not in parts[1]:
                print("usage: remove owner/repo")
                continue
            owner, repo = parts[1].split("/", 1)
            if scraper.remove_repo(owner, repo):
                print(f"removed {owner}/{repo}")
            else:
                print(f"can't remove {owner}/{repo} — currently scraping")

        elif action == "list":
            print(scraper.list_repos() or "  (empty)")

        elif action == "status":
            print(scraper.status())

        elif action == "skip":
            with scraper.state_lock:
                for owner, repo in scraper._workers:
                    scraper.skip(owner, repo)
                    print(f"skipping {owner}/{repo}")
                    break
                else:
                    print("nothing currently scraping")

        elif action == "pause":
            with scraper.state_lock:
                scraper.paused = True
            print("paused")

        elif action == "resume":
            with scraper.state_lock:
                scraper.paused = False
            print("resumed")

        else:
            print(f"unknown command: {action} (type help)")


def batch(scraper):
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(_LOG_FORMAT)
    log.addHandler(sh)
    for owner, repo in scraper.repos.copy():
        scraper._collect_repo(owner, repo)
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
    log.info("done: %s", OUT)


if __name__ == "__main__":
    import sys

    scraper = Scraper()
    for owner, repo in DEFAULT_REPOS:
        scraper.add_repo(owner, repo)

    if "--batch" in sys.argv:
        batch(scraper)
    else:
        try:
            repl(scraper)
        except KeyboardInterrupt:
            scraper.stop()
            print("\nsaving progress...")
