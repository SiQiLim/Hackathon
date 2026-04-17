
from datetime import datetime

# In-memory issue store
_issues = []
_next_issue_id = 1

# FIX #2: maps any activity_id → issue_id, not just the original source message.
# This allows reply chains to be traced back to an issue even if the reply
# is to a question or comment, not the original issue report message.
_activity_to_issue: dict[str, int] = {}


def _now_iso() -> str:
    return datetime.utcnow().isoformat()


def add_issue(
    description: str,
    raised_by: str,
    source_activity_id: str | None = None,
    conversation_id: str | None = None,
) -> dict:
    global _next_issue_id

    issue = {
        "id": _next_issue_id,
        "description": description,
        "raised_by": raised_by,
        "status": "open",
        "resolution": None,
        "resolved_by": None,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "comments": [],
        "source_activity_id": source_activity_id,
        "conversation_id": conversation_id,
    }

    _issues.append(issue)

    # auto-link the source activity to this issue
    if source_activity_id:
        _activity_to_issue[source_activity_id] = _next_issue_id

    _next_issue_id += 1
    return issue


def link_activity_to_issue(activity_id: str, issue_id: int) -> None:
    """
    FIX #2: Link any Teams message activity_id to an issue.
    Called every time a message is appended to an issue, so future
    replies to that message can be traced back to the issue.
    """
    _activity_to_issue[activity_id] = issue_id


def get_issue_by_any_activity_id(activity_id: str) -> dict | None:
    """
    FIX #2: Look up an issue by ANY activity_id linked to it,
    not just the original source message that created the issue.
    """
    issue_id = _activity_to_issue.get(activity_id)
    if issue_id is None:
        return None
    return get_issue_by_id(issue_id)


def get_open_issues() -> list:
    return [issue for issue in _issues if issue["status"] == "open"]


def get_resolved_issues() -> list:
    return [issue for issue in _issues if issue["status"] == "resolved"]


def get_pending_issues() -> list:
    return [issue for issue in _issues if issue["status"] == "pending"]


def get_issue_by_id(issue_id: int) -> dict | None:
    for issue in _issues:
        if issue["id"] == issue_id:
            return issue
    return None


def get_issue_by_source_activity_id(activity_id: str) -> dict | None:
    for issue in _issues:
        if issue.get("source_activity_id") == activity_id:
            return issue
    return None


def resolve_issue(issue_id: int, resolution: str, resolved_by: str) -> dict | None:
    issue = get_issue_by_id(issue_id)
    if not issue:
        return None

    issue["status"] = "resolved"
    issue["resolution"] = resolution
    issue["resolved_by"] = resolved_by
    issue["updated_at"] = _now_iso()
    return issue


def mark_issue_pending(issue_id: int, note: str | None = None, updated_by: str | None = None) -> dict | None:
    issue = get_issue_by_id(issue_id)
    if not issue:
        return None

    issue["status"] = "pending"
    issue["updated_at"] = _now_iso()

    if note:
        if "comments" not in issue:
            issue["comments"] = []
        issue["comments"].append({
            "text": note,
            "author": updated_by,
            "timestamp": _now_iso(),
        })
        author_prefix = f"{updated_by}: " if updated_by else ""
        issue["description"] = f"{issue['description']}\nPending update: {author_prefix}{note}"

    return issue


def get_latest_open_issue_by_sender(sender: str) -> dict | None:
    sender_open_issues = [
        issue for issue in _issues
        if issue["status"] == "open" and issue["raised_by"] == sender
    ]

    if not sender_open_issues:
        return None

    return sender_open_issues[-1]


def update_issue_description(issue_id: int, new_description: str) -> dict | None:
    issue = get_issue_by_id(issue_id)
    if not issue:
        return None

    issue["description"] = new_description
    issue["updated_at"] = _now_iso()
    return issue


def append_issue_comment(issue_id: int, comment: str, author: str | None = None) -> dict | None:
    issue = get_issue_by_id(issue_id)
    if not issue:
        return None

    issue["comments"].append({
        "text": comment,
        "author": author,
        "timestamp": _now_iso(),
    })

    author_prefix = f"{author}: " if author else ""
    issue["description"] = f"{issue['description']}\nAdditional update: {author_prefix}{comment}"
    issue["updated_at"] = _now_iso()
    return issue


def reset_issues():
    global _issues, _next_issue_id, _activity_to_issue
    _issues = []
    _next_issue_id = 1
    _activity_to_issue = {}