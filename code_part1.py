"""Baseline Email Assistant - Tasks 1 & 2 (Ignore & Notify)"""

import os
import warnings
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from prompts import agent_system_prompt, triage_system_prompt, triage_user_prompt

_ = load_dotenv(Path(__file__).with_name(".env"))

if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit(
        "OPENAI_API_KEY is not set. Open the .env file next to code.py, "
        "paste your OpenAI key after OPENAI_API_KEY=, save it and run again."
    )

# --- Setup Profile and Triage Rules ---

profile = {
    "name": "Your Name",  # <-- Replace with your first name
    "full_name": "Your Full Name",  # <-- Replace with your full name
    "user_profile_background": "You are a student in DSC 565 - Building Generative AI Applications responding to emails about the class",
}

prompt_instructions = {
    "triage_rules": {
        "ignore": "Marketing spam, promotional ads for AI tools/APIs, or unrelated newsletters.",
        "notify": "Important class or project team updates that require awareness (e.g., a teammate missing a meeting), but no immediate reply.",
        "respond": "Direct questions from classmates or professors about DSC 565 coursework, assignments, or meeting scheduling.",
    },
    "agent_instructions": "Use these tools when appropriate to help manage tasks efficiently.",
}

# Task 1 Email: Spam -> Expected classification: "ignore"
email_task_1 = {
    "from": "AI Essay Writer <promo@aiessaypro.com>",
    "to": "Your Full Name <your.email@school.com>",
    "subject": "50% Off Unlimited AI Essay Writing + Free LLM API Credits!",
    "body": """
Upgrade to AI Essay Writer Pro today and get 50% off your first year plus $20 in discounted LLM API credits!

Click here to claim your limited-time subscription offer before midnight!
""",
}

# Task 2 Email: Team Notification -> Expected classification: "notify"
email_task_2 = {
    "from": "Alex Rivera <alex.rivera@school.com>",
    "to": "Your Full Name <your.email@school.com>",
    "subject": "DSC 565 Project Meeting - Out Sick Today",
    "body": """
Hey team,

Just wanted to give you a heads-up that I came down with the flu last night and won't be able to make it to our DSC 565 project meeting today. I'll catch up on the notes and push my code updates tomorrow once I'm feeling better.

Thanks,
Alex
""",
}

# --- Define Triage Router ---

llm = init_chat_model("openai:gpt-4o-mini")


class Router(BaseModel):
    """Analyze the unread email and route it according to its content."""

    reasoning: str = Field(
        description="Step-by-step reasoning behind the classification."
    )
    classification: Literal["ignore", "respond", "notify"] = Field(
        description="The classification of an email: 'ignore' for irrelevant/spam emails, "
        "'notify' for important information that doesn't require a response, "
        "'respond' for emails that need a reply",
    )


llm_router = llm.with_structured_output(Router)

system_prompt = triage_system_prompt.format(
    full_name=profile["full_name"],
    name=profile["name"],
    examples=None,
    user_profile_background=profile["user_profile_background"],
    triage_no=prompt_instructions["triage_rules"]["ignore"],
    triage_notify=prompt_instructions["triage_rules"]["notify"],
    triage_email=prompt_instructions["triage_rules"]["respond"],
)

# Run Triage for Task 1 & Task 2
for task_name, current_email in [("Task 1 (Spam)", email_task_1), ("Task 2 (Notification)", email_task_2)]:
    user_prompt = triage_user_prompt.format(
        author=current_email["from"],
        to=current_email["to"],
        subject=current_email["subject"],
        email_thread=current_email["body"],
    )
    result = llm_router.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    print(f"\n--- Triage result for {task_name} ---")
    print(result)