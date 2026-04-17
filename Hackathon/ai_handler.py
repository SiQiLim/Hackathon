
import json
import os
import httpx

OPENAI_API_URL = "https://api.openai.com/v1/responses"
MODEL = "gpt-5"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


async def _call_openai(prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENAI_API_KEY}",
    }

    payload = {
        "model": MODEL,
        "instructions": "Return only valid JSON. Do not include markdown fences or extra text.",
        "input": prompt,
        "max_output_tokens": 1200,
        "reasoning": {
            "effort": "minimal"
        },
        "text": {
            "format": {
                "type": "text"
            }
        }
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            OPENAI_API_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            try:
                err = response.json()
            except Exception:
                err = response.text
            raise RuntimeError(f"OpenAI API error: {err}")

        data = response.json()

        if data.get("status") == "incomplete":
            raise RuntimeError(f"OpenAI response incomplete: {data}")

        if data.get("output_text"):
            return data["output_text"].strip()

        text_blocks = []
        for item in data.get("output", []):
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") in ("output_text", "text") and "text" in content:
                        text_blocks.append(content["text"])

        if not text_blocks:
            raise RuntimeError(f"No text returned from OpenAI: {data}")

        return "\n".join(text_blocks).strip()


# FIX #4: accepts recent_messages list to give the LLM conversation context.
# This helps classify messages from new participants (e.g. Rolan) correctly
# as follow-ups rather than new issues, because the LLM can see what was
# discussed before.
async def classify_message(text: str, recent_messages: list[dict] | None = None) -> dict:
    history_block = ""
    if recent_messages and len(recent_messages) > 1:
        # exclude the current message (last one) from history display
        prior = recent_messages[:-1]
        history_lines = "\n".join([f"{m['sender']}: {m['text']}" for m in prior])
        history_block = f"""Recent conversation context:
{history_lines}

"""

    prompt = f"""{history_block}Analyze this Teams chat message and classify it.

Message: "{text}"

Respond ONLY with a JSON object, no markdown, no explanation:
{{
  "type": "issue" | "resolution" | "pending" | "other",
  "description": "concise summary of the issue or resolution, or null if other",
  "issue_id": null
}}

Rules:
- "issue": the person is reporting a problem, bug, error, or something not working
- "resolution": the person confirms a problem is fully fixed, working, or resolved
- "pending": the person is actively investigating, checking, monitoring, or asking someone to try again — not yet resolved
- "other": normal conversation, questions directed at people, greetings, or delegation messages like "can you check this"
- Use the conversation context above to determine if the message is a follow-up to an existing topic
- Messages from new participants discussing the same incident as the conversation above should be "pending" or "resolution", not a new "issue"
- Messages saying a ticket is fixed, resolved, or working now should be "resolution"
- Messages saying cannot resolve, failed, error, not working should be "issue"

Examples of "pending":
- "We're looking into it"
- "Can you try again?"
- "Investigating the backend issue"
- "Monitoring the situation"
- "drain should have still went in, just need to check the script output"

Examples of "other":
- "Can you please check this?" (delegation, no problem being reported)
- "Any error in specific?" (question)
- "Hi team" (greeting)
"""
    raw = await _call_openai(prompt)
    try:
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        print("classify_message parse failed:", e)
        print("raw response:", raw)
        return {"type": "other", "description": None, "issue_id": None}


async def find_duplicate(new_description: str, open_issues: list) -> dict:
    if not open_issues:
        return {"is_duplicate": False, "matched_issue_id": None, "reason": "No open issues"}

    issues_text = "\n".join(
        [f"Issue #{i['id']} (raised by {i['raised_by']}): {i['description']}" for i in open_issues]
    )

    prompt = f"""You are checking if a new issue is a duplicate of existing open issues.

New issue: "{new_description}"

Existing open issues:
{issues_text}

Respond ONLY with a JSON object, no markdown, no explanation:
{{
  "is_duplicate": true | false,
  "matched_issue_id": <issue id as integer, or null>,
  "reason": "brief explanation"
}}

Consider it a duplicate if the core problem is the same, even if worded differently.
"""
    raw = await _call_openai(prompt)
    try:
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        print("find_duplicate parse failed:", e)
        print("raw response:", raw)
        return {"is_duplicate": False, "matched_issue_id": None, "reason": "Could not determine"}


# FIX #3: now returns a list of outcomes instead of a single resolved_issue_id.
# This handles mixed messages like "INC1234 still failing, INC4567 all good"
# where one issue gets resolved and another stays open — both are handled correctly.
async def identify_resolved_issue(message_text: str, open_issues: list) -> dict:
    if not open_issues:
        return {"outcomes": []}

    issues_text = "\n".join(
        [f"Issue #{i['id']} (raised by {i['raised_by']}): {i['description']}" for i in open_issues]
    )

    prompt = f"""Someone just posted a message in a Teams chat. For each open issue below,
determine if it was resolved, is still open, or is now pending investigation.

Message: "{message_text}"

Open issues:
{issues_text}

Respond ONLY with a JSON object, no markdown, no explanation:
{{
  "outcomes": [
    {{
      "issue_id": <integer>,
      "status": "resolved" | "pending" | "open",
      "note": "concise one-line summary of what was said about this issue"
    }}
  ]
}}

Rules:
- Only include issues that are clearly mentioned or implied by the message
- "resolved" means explicitly confirmed fixed or working
- "pending" means still being investigated, checked, or monitored
- "open" means still broken, failed, or no meaningful update
- If a message mentions mixed results across issues, reflect that per issue
- If the message does not mention an issue at all, do not include it in outcomes
"""
    raw = await _call_openai(prompt)
    try:
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        print("identify_resolved_issue parse failed:", e)
        print("raw response:", raw)
        return {"outcomes": []}