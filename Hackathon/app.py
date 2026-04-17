
from dotenv import load_dotenv
load_dotenv()

import re
from collections import deque

from microsoft_agents.hosting.core import (
    AgentApplication,
    TurnState,
    TurnContext,
    MemoryStorage,
)
from microsoft_agents.hosting.core.authorization import (
    AnonymousTokenProvider,
    ClaimsIdentity,
    AgentAuthConfiguration,
)
from microsoft_agents.hosting.aiohttp import CloudAdapter
from start_server import start_server
from issue_store import (
    add_issue,
    get_open_issues,
    get_pending_issues,
    get_resolved_issues,
    resolve_issue,
    mark_issue_pending,
    get_issue_by_id,
    get_issue_by_source_activity_id,
    get_latest_open_issue_by_sender,
    append_issue_comment,
    # FIX #2: import new activity-to-issue mapping functions
    link_activity_to_issue,
    get_issue_by_any_activity_id,
)
from ai_handler import classify_message, find_duplicate, identify_resolved_issue

# FIX #4: rolling buffer of recent messages for conversation context
# Stores last 15 messages as {"sender": ..., "text": ...}
_recent_messages: deque = deque(maxlen=15)


class LocalTokenProvider(AnonymousTokenProvider):
    async def get_access_token(self, resource_url: str, scopes: list, force_refresh: bool = False) -> str:
        return "local-dev-token"


class AnonymousConnections:
    def __init__(self):
        self._provider = LocalTokenProvider()

    def get_connection(self, connection_name: str):
        return self._provider

    def get_default_connection(self):
        return self._provider

    def get_token_provider(self, claims_identity: ClaimsIdentity, service_url: str):
        return self._provider

    def get_default_connection_configuration(self):
        return AgentAuthConfiguration()


connection_manager = AnonymousConnections()

AGENT_APP = AgentApplication[TurnState](
    storage=MemoryStorage(),
    adapter=CloudAdapter(connection_manager=connection_manager),
)


def format_issue(issue: dict) -> str:
    if issue["status"] == "resolved":
        status = "✅ Resolved"
    elif issue["status"] == "pending":
        status = "🟡 Pending to be resolved"
    else:
        status = "🔴 Open"

    lines = [
        f"**#{issue['id']}** — {issue['description']}",
        f"Raised by: {issue['raised_by']} | {status}",
    ]

    if issue["status"] == "resolved":
        lines.append(f"Fix: {issue['resolution']} (by {issue['resolved_by']})")

    return "\n".join(lines)


def get_sender_name(context: TurnContext) -> str:
    try:
        sender_name = context.activity.from_property.name
        return sender_name or "Someone"
    except Exception:
        return "Someone"


def get_reply_to_id(context: TurnContext) -> str | None:
    activity = context.activity
    reply_to_id = getattr(activity, "reply_to_id", None)
    if reply_to_id:
        return reply_to_id

    reply_to_id = getattr(activity, "replyToId", None)
    if reply_to_id:
        return reply_to_id

    return None


def get_activity_id(context: TurnContext) -> str | None:
    return getattr(context.activity, "id", None)


def get_conversation_id(context: TurnContext) -> str | None:
    conversation = getattr(context.activity, "conversation", None)
    if not conversation:
        return None
    return getattr(conversation, "id", None)


def extract_ticket_id(text: str):
    lower = text.lower()

    m = re.search(r"\b(inc[- ]?\d+)\b", lower)
    if m:
        return m.group(1).replace(" ", "").replace("-", "").upper()

    m = re.search(r"\bticket\s*#?\s*([a-z]*\d+)\b", lower)
    if m:
        return m.group(1).replace("-", "").upper()

    return None


def extract_issue_reference(text: str):
    m = re.search(r"issue\s*#(\d+)", text.lower())
    if m:
        return int(m.group(1))
    return None


def looks_like_followup_message(new_text: str, existing_description: str) -> bool:
    new_text_lower = new_text.lower()

    explicit_followup_phrases = [
        "adding on",
        "following up",
        "any updates",
        "been trying",
        "for the past",
        "still cannot",
        "still cant",
        "still can't",
        "tried 3 times",
        "tried three times",
        "next step",
        "same issue",
        "more details",
        "additional details",
        "on the osm portal",
        "INC",
        # FIX #1: added to catch "Same for INC4567 as well" style messages
        "same for",
        "also for",
    ]

    if any(phrase in new_text_lower for phrase in explicit_followup_phrases):
        return True

    new_ticket = extract_ticket_id(new_text)
    existing_ticket = extract_ticket_id(existing_description)

    if new_ticket and existing_ticket and new_ticket == existing_ticket:
        return True

    return False


def looks_like_pending_update(text: str, summary: str | None = None) -> bool:
    """Keyword-based safety net to catch pending updates the LLM may have missed."""
    combined = f"{text} {summary or ''}".lower()

    pending_phrases = [
        "checking",
        "investigating",
        "looking into it",
        "please try again",
        "try again",
        "marked as duplicate",
        "duplicate ticket",
        "while we investigate",
        "monitoring",
        "waiting for confirmation",
        "can you close this ticket",
        "can you close the ticket",
        "retriggered",
        "backend triggered",
        "backend retriggered",
        "close the extra ticket",
        "edge case",
    ]

    resolved_phrases = [
        "resolved now",
        "fixed now",
        "issue is fixed",
        "can be closed now",
        "working now",
        "confirmed fixed",
        "completed successfully",
        "done already",
    ]

    if any(phrase in combined for phrase in resolved_phrases):
        return False

    return any(phrase in combined for phrase in pending_phrases)


async def _handle_outcomes(context: TurnContext, outcomes: list, sender: str):
    """
    FIX #3: loops through multi-outcome results from identify_resolved_issue()
    and handles each issue independently instead of only handling one.
    """
    for outcome in outcomes:
        issue_id = outcome.get("issue_id")
        status = outcome.get("status")
        note = outcome.get("note") or ""

        if not issue_id:
            continue

        if status == "resolved":
            if looks_like_pending_update(note):
                # Keyword safety net: override to pending if LLM was overconfident
                issue = mark_issue_pending(issue_id, note=note, updated_by=sender)
                if issue:
                    await context.send_activity(
                        f"🟡 **Issue #{issue['id']}** is now pending resolution.\n"
                        f"**Update:** {note}\n\n"
                        f"Use `/pending` to see all pending issues."
                    )
            else:
                issue = resolve_issue(issue_id, note, sender)
                if issue:
                    await context.send_activity(
                        f"✅ **Issue #{issue['id']}** has been resolved!\n"
                        f"**Fix logged:** {note}\n\n"
                        f"Use `/resolved` to see all resolved issues."
                    )

        elif status == "pending":
            issue = mark_issue_pending(issue_id, note=note, updated_by=sender)
            if issue:
                await context.send_activity(
                    f"🟡 **Issue #{issue['id']}** is now pending resolution.\n"
                    f"**Update:** {note}\n\n"
                    f"Use `/pending` to see all pending issues."
                )

        elif status == "open":
            issue = append_issue_comment(issue_id, note, author=sender)
            if issue:
                await context.send_activity(
                    f"📝 **Issue #{issue['id']}** still open.\n"
                    f"**Update added:** {note}\n\n"
                    f"Use `/issues` to see all open issues."
                )


async def _welcome(context: TurnContext, _: TurnState):
    await context.send_activity(
        "👋 **Issue Tracker Bot** is here!\n\n"
        "I automatically detect issues raised in this chat and track their resolutions.\n\n"
        "**Commands:**\n"
        "• `/issues` — list all open issues\n"
        "• `/pending` — list all issues pending resolution\n"
        "• `/resolved` — list resolved issues\n"
        "• `/issue <description>` — manually log an issue\n"
        "• `/resolve <id> <resolution>` — manually mark an issue as resolved\n"
        "• `/help` — show this message"
    )


async def _list_open(context: TurnContext, _: TurnState):
    issues = get_open_issues()
    if not issues:
        await context.send_activity("✅ No open issues right now!")
        return

    lines = ["**🔴 Open Issues:**\n"] + [format_issue(i) for i in issues]
    await context.send_activity("\n\n".join(lines))


async def _list_pending(context: TurnContext, _: TurnState):
    issues = get_pending_issues()
    if not issues:
        await context.send_activity("No pending issues right now.")
        return

    lines = ["**🟡 Pending to be resolved:**\n"] + [format_issue(i) for i in issues]
    await context.send_activity("\n\n".join(lines))


async def _list_resolved(context: TurnContext, _: TurnState):
    issues = get_resolved_issues()
    if not issues:
        await context.send_activity("No resolved issues yet.")
        return

    lines = ["**✅ Resolved Issues:**\n"] + [format_issue(i) for i in issues]
    await context.send_activity("\n\n".join(lines))


async def _manual_issue(context: TurnContext, _: TurnState):
    text = context.activity.text or ""
    description = text[len("/issue"):].strip()
    if not description:
        await context.send_activity("Usage: `/issue <description>`")
        return

    sender = get_sender_name(context)
    open_issues = get_open_issues() + get_pending_issues()

    dup = await find_duplicate(description, open_issues)
    if dup["is_duplicate"] and dup["matched_issue_id"]:
        original = get_issue_by_id(dup["matched_issue_id"])
        await context.send_activity(
            f"⚠️ This looks similar to **Issue #{original['id']}** raised by **{original['raised_by']}**:\n"
            f"> {original['description']}\n\n"
            f"Issue logged anyway as a new entry."
        )

    issue = add_issue(
        description=description,
        raised_by=sender,
        source_activity_id=get_activity_id(context),
        conversation_id=get_conversation_id(context),
    )
    await context.send_activity(f"📝 Logged **Issue #{issue['id']}**: {description}")


async def _manual_resolve(context: TurnContext, _: TurnState):
    text = context.activity.text or ""
    parts = text[len("/resolve"):].strip().split(" ", 1)
    if len(parts) < 2 or not parts[0].isdigit():
        await context.send_activity("Usage: `/resolve <id> <resolution description>`")
        return

    issue_id = int(parts[0])
    resolution = parts[1].strip()
    sender = get_sender_name(context)

    issue = resolve_issue(issue_id, resolution, sender)
    if not issue:
        await context.send_activity(f"❌ Issue #{issue_id} not found.")
        return

    await context.send_activity(
        f"✅ **Issue #{issue_id}** marked as resolved!\n"
        f"**Fix:** {resolution}"
    )


AGENT_APP.conversation_update("membersAdded")(_welcome)
AGENT_APP.message("/help")(_welcome)
AGENT_APP.message("/issues")(_list_open)
AGENT_APP.message("/pending")(_list_pending)
AGENT_APP.message("/resolved")(_list_resolved)
AGENT_APP.message("/issue")(_manual_issue)
AGENT_APP.message("/resolve")(_manual_resolve)


@AGENT_APP.activity("message")
async def on_message(context: TurnContext, _: TurnState):
    text = context.activity.text or ""

    if text.startswith("/"):
        return

    sender = get_sender_name(context)
    activity_id = get_activity_id(context)
    reply_to_id = get_reply_to_id(context)

    # FIX #4: add this message to the rolling conversation history buffer
    # before classifying, so the LLM has full context of recent messages
    _recent_messages.append({"sender": sender, "text": text})

    try:
        # FIX #4: pass conversation history to classify_message so new
        # participants (e.g. Rolan) are understood in context
        classification = await classify_message(text, list(_recent_messages))
    except Exception as e:
        await context.send_activity(f"⚠️ AI classification failed: {str(e)}")
        return

    # ----------------------------------------------------------------
    # 1) Strongest signal: Teams reply metadata
    # ----------------------------------------------------------------
    if reply_to_id:
        # FIX #2: check both the original issue source AND any message
        # that was previously linked to an issue (e.g. a question in the thread)
        linked_issue = (
            get_issue_by_source_activity_id(reply_to_id)
            or get_issue_by_any_activity_id(reply_to_id)
        )

        if linked_issue and linked_issue["status"] in ("open", "pending"):

            # FIX #2: link this activity_id to the same issue so future
            # replies in this thread can also be traced back
            if activity_id:
                link_activity_to_issue(activity_id, linked_issue["id"])

            # LLM or keyword says this reply is a pending update
            if classification["type"] == "pending" or (
                classification["type"] == "resolution"
                and looks_like_pending_update(text)
            ):
                try:
                    # FIX #3: identify_resolved_issue now returns outcomes list
                    result = await identify_resolved_issue(text, [linked_issue])
                except Exception as e:
                    await context.send_activity(f"⚠️ Resolution matching failed: {str(e)}")
                    return

                outcomes = result.get("outcomes", [])
                if outcomes:
                    await _handle_outcomes(context, outcomes, sender)
                else:
                    pending_issue = mark_issue_pending(
                        linked_issue["id"],
                        note=text,
                        updated_by=sender,
                    )
                    if pending_issue:
                        await context.send_activity(
                            f"🟡 Reply linked to **Issue #{pending_issue['id']}** and marked as pending.\n"
                            f"Use `/pending` to see all pending issues."
                        )
                return

            # LLM says this reply is a resolution
            if classification["type"] == "resolution":
                try:
                    result = await identify_resolved_issue(text, [linked_issue])
                except Exception as e:
                    await context.send_activity(f"⚠️ Resolution matching failed: {str(e)}")
                    return

                outcomes = result.get("outcomes", [])
                if outcomes:
                    await _handle_outcomes(context, outcomes, sender)
                else:
                    resolved = resolve_issue(linked_issue["id"], text, sender)
                    if resolved:
                        await context.send_activity(
                            f"✅ Reply linked to **Issue #{resolved['id']}** and marked as resolved!\n"
                            f"Use `/resolved` to see all resolved issues."
                        )
                return

            # Otherwise just append as a comment
            updated = append_issue_comment(linked_issue["id"], text, author=sender)
            await context.send_activity(
                f"📝 Reply linked to **Issue #{updated['id']}** and added as an update:\n"
                f"> {text}\n\n"
                f"Use `/issues` or `/pending` to see current issues."
            )
            return

    # ----------------------------------------------------------------
    # 2) LLM classified as a new issue
    # ----------------------------------------------------------------
    if classification["type"] == "issue":
        description = classification["description"] or text

        # Explicit "issue #N" reference in message
        referenced_issue_id = extract_issue_reference(text)
        if referenced_issue_id is not None:
            referenced_issue = get_issue_by_id(referenced_issue_id)
            if referenced_issue and referenced_issue["status"] in ("open", "pending"):
                updated_issue = append_issue_comment(referenced_issue_id, text, author=sender)
                # FIX #2: link this message to the issue for future reply threading
                if activity_id:
                    link_activity_to_issue(activity_id, updated_issue["id"])
                await context.send_activity(
                    f"📝 Added your update to **Issue #{updated_issue['id']}**:\n"
                    f"> {text}\n\n"
                    f"Use `/issues` or `/pending` to see current issues."
                )
                return

        # FIX #1: looks_like_followup_message now includes "same for" / "also for"
        # so "Same for INC4567 as well" correctly appends to existing issue
        recent_issue = get_latest_open_issue_by_sender(sender)
        if recent_issue and looks_like_followup_message(text, recent_issue["description"]):
            updated_issue = append_issue_comment(recent_issue["id"], text, author=sender)
            # FIX #2: link this message to the issue
            if activity_id:
                link_activity_to_issue(activity_id, updated_issue["id"])
            await context.send_activity(
                f"📝 Added more details to **Issue #{updated_issue['id']}**:\n"
                f"> {text}\n\n"
                f"Use `/issues` or `/pending` to see current issues."
            )
            return

        # Duplicate check
        open_issues = get_open_issues() + get_pending_issues()
        try:
            dup = await find_duplicate(description, open_issues)
        except Exception as e:
            await context.send_activity(f"⚠️ Duplicate check failed: {str(e)}")
            return

        if dup["is_duplicate"] and dup["matched_issue_id"]:
            original = get_issue_by_id(dup["matched_issue_id"])
            if original and original["status"] in ("open", "pending"):
                updated_issue = append_issue_comment(original["id"], text, author=sender)
                # FIX #2: link this message to the issue
                if activity_id:
                    link_activity_to_issue(activity_id, updated_issue["id"])
                await context.send_activity(
                    f"⚠️ This looks similar to **Issue #{original['id']}** raised by **{original['raised_by']}**.\n"
                    f"I added your message as an update instead of creating a new issue.\n\n"
                    f"Use `/issues` or `/pending` to see current issues."
                )
                return

        # Brand new issue
        issue = add_issue(
            description=description,
            raised_by=sender,
            source_activity_id=activity_id,
            conversation_id=get_conversation_id(context),
        )
        # FIX #2: link this message to the new issue
        if activity_id:
            link_activity_to_issue(activity_id, issue["id"])
        await context.send_activity(
            f"📝 Issue detected and logged as **#{issue['id']}**:\n"
            f"> {description}\n\n"
            f"Use `/issues` to see all open issues."
        )

    # ----------------------------------------------------------------
    # 3) LLM classified as pending (investigating, checking, try again)
    # ----------------------------------------------------------------
    elif classification["type"] == "pending":
        open_issues = get_open_issues() + get_pending_issues()

        try:
            result = await identify_resolved_issue(text, open_issues)
        except Exception as e:
            await context.send_activity(f"⚠️ Resolution matching failed: {str(e)}")
            return

        # FIX #3: handle outcomes list
        outcomes = result.get("outcomes", [])
        if outcomes:
            await _handle_outcomes(context, outcomes, sender)
        else:
            await context.send_activity(
                "I detected a possible update, but couldn't confidently match it to an open issue."
            )

    # ----------------------------------------------------------------
    # 4) LLM classified as resolution
    # ----------------------------------------------------------------
    elif classification["type"] == "resolution":
        open_issues = get_open_issues() + get_pending_issues()

        try:
            result = await identify_resolved_issue(text, open_issues)
        except Exception as e:
            await context.send_activity(f"⚠️ Resolution matching failed: {str(e)}")
            return

        # FIX #3: handle outcomes list — each issue gets its own correct status
        outcomes = result.get("outcomes", [])
        if outcomes:
            await _handle_outcomes(context, outcomes, sender)
        else:
            await context.send_activity(
                "I detected a possible resolution, but I couldn't confidently match it to an open issue."
            )


@AGENT_APP.activity("installationUpdate")
async def on_installation_update(context: TurnContext, _: TurnState):
    pass


if __name__ == "__main__":
    try:
        print("Starting Issue Tracker Bot on http://localhost:3978")
        start_server(AGENT_APP, None)
    except Exception as error:
        print("FATAL ERROR:", repr(error))
        raise