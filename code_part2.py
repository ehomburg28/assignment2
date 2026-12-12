"""Baseline Email Assistant - 5-Level Priority Triage for DSC 565 (25 Test Emails)"""

import os
import warnings
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from prompts import agent_system_prompt, triage_user_prompt

_ = load_dotenv(Path(__file__).with_name(".env"))

if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit(
        "OPENAI_API_KEY is not set. Open the .env file next to code.py, "
        "paste your OpenAI key after OPENAI_API_KEY=, save it and run again."
    )

# --- Setup Profile and 5-Category Triage Rules ---

profile = {
    "name": "Emma Homburg",  # <-- Replace with your first name
    "full_name": "Emma Homburg",  # <-- Replace with Emma Homburg
    "user_profile_background": "You are a student in DSC 565 - Building Generative AI Applications responding to emails about the class",
}

prompt_instructions = {
    "triage_rules": {
        "lowest": "Spam and advertisements (for example, promotions for paid AI writing tools, discounted LLM API credits, or unsolicited SaaS marketing).",
        "low": "Informational messages that need no action (for example, a generative AI newsletter, optional guest talk announcement, or general department digest).",
        "medium": "Routine class matters with no close deadline (for example, a classmate asking about a prompt engineering reading, general study group planning, or clarifying next week's lecture topic).",
        "high": "Time-sensitive coursework (for example, a teammate needs your RAG pipeline code before tomorrow's project check-in, an assignment due within 24-48 hours, or a lab submission issue).",
        "highest": "Urgent items that need immediate action (for example, the instructor reports your LLM API key is exposed in a public repository, a critical production/demo failure right before presentation, or an immediate academic integrity/account security alert).",
    },
    "agent_instructions": "Use these tools when appropriate to help manage tasks efficiently.",
}

# Custom 5-category triage system prompt replacing the 3-bucket version in prompts.py
triage_system_prompt_5_levels = """
<Role>
You are {full_name}'s email triage assistant. Your job is to classify incoming emails into one of five priority levels: lowest, low, medium, high, or highest.
</Role>

<Background>
{user_profile_background}
</Background>

<Instructions>
Categorize each email into one of the five priority levels below based on the rules:

1. lowest: {triage_lowest}
2. low: {triage_low}
3. medium: {triage_medium}
4. high: {triage_high}
5. highest: {triage_highest}

Analyze the sender, subject, urgency, deadline proximity, and relevance to DSC 565 carefully before choosing the exact classification.
</Instructions>
"""

# --- Define the 5-Category Router ---

llm = init_chat_model("openai:gpt-4o-mini")


class Router(BaseModel):
    """Analyze the unread email and classify its priority level for DSC 565."""

    reasoning: str = Field(
        description="Step-by-step reasoning behind the priority classification."
    )
    classification: Literal["lowest", "low", "medium", "high", "highest"] = Field(
        description="The priority classification of an email: "
        "'lowest' for spam and advertisements; "
        "'low' for informational messages needing no action; "
        "'medium' for routine class matters with no close deadline; "
        "'high' for time-sensitive coursework; "
        "'highest' for urgent items requiring immediate action.",
    )


llm_router = llm.with_structured_output(Router)

system_prompt = triage_system_prompt_5_levels.format(
    full_name=profile["full_name"],
    user_profile_background=profile["user_profile_background"],
    triage_lowest=prompt_instructions["triage_rules"]["lowest"],
    triage_low=prompt_instructions["triage_rules"]["low"],
    triage_medium=prompt_instructions["triage_rules"]["medium"],
    triage_high=prompt_instructions["triage_rules"]["high"],
    triage_highest=prompt_instructions["triage_rules"]["highest"],
)

# --- 25 Test Emails (5 per Category) ---

test_emails = [
    # ==================== LOWEST (5) ====================
    {
        "expected": "lowest",
        "from": "AI Essay Pro <deals@aiessaypro.io>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Write Your DSC 565 Papers 10x Faster - 40% Off!",
        "body": "Struggling with college essays? Subscribe to AI Essay Pro today and get 40% off our unlimited GPT-powered writing assistant. Click now to start your paid trial!",
    },
    {
        "expected": "lowest",
        "from": "TokenBoost Cloud <sales@tokenboost.ai>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "FLASH SALE: Cheap LLM API Credits for Students!",
        "body": "Buy $100 in discounted LLM inference credits and get $50 free! Limited-time promotional offer for developers. Upgrade your plan before midnight.",
    },
    {
        "expected": "lowest",
        "from": "SlideGenius AI <promo@slidegenius.app>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Auto-Generate Your Final Presentation Decks in 1 Click",
        "body": "Don't waste hours making slides! Our premium AI deck builder turns prompts into pitch decks. Use code STUDENT25 at checkout for 25% off.",
    },
    {
        "expected": "lowest",
        "from": "PromptMarket <offers@promptmarket.co>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Buy 5,000 Proven ChatGPT & Claude Prompts for $19",
        "body": "Unlock our mega-bundle of viral prompts for coding, marketing, and data science. Special discount ends tonight—grab your copy now!",
    },
    {
        "expected": "lowest",
        "from": "VectorHost Enterprise <marketing@vectorhost.io>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Switch Your Vector Database & Win an iPad!",
        "body": "Book a 15-minute enterprise sales demo of VectorHost Cloud this week and be entered into a raffle to win a brand-new iPad Pro.",
    },
    # ==================== LOW (5) ====================
    {
        "expected": "low",
        "from": "The Batch Newsletter <newsletter@deeplearning.ai>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Weekly GenAI Digest: New Open-Weight Reasoning Models",
        "body": "Welcome to this week's edition of The Batch! In this issue: benchmarks on new open-weight models, trends in agentic workflows, and highlights from recent AI conferences.",
    },
    {
        "expected": "low",
        "from": "Data Science Department <ds-events@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Optional Guest Talk Next Month: AI Ethics in Healthcare",
        "body": "Join us next month in the auditorium for an optional guest lecture by Dr. Elena Vance on evaluating LLM hallucinations in clinical settings. Free pizza provided; no RSVP required.",
    },
    {
        "expected": "low",
        "from": "University Library <library-news@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "New O'Reilly Generative AI eBooks Added to Catalog",
        "body": "FYI: The university library has added 15 new digital titles on LangChain, vector search, and LLM evaluation to our online collection for general student reading.",
    },
    {
        "expected": "low",
        "from": "AI Student Club <aiclub@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Monthly Club Recap & Hackathon Photo Album",
        "body": "Thanks to everyone who stopped by our social mixer last Friday! Check out the photo album link below and stay tuned for next semester's club announcements.",
    },
    {
        "expected": "low",
        "from": "LangChain Community <digest@langchain.dev>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "LangGraph Release Notes & Community Showcase - December",
        "body": "Here is your monthly roundup of community blog posts, open-source integrations, and release highlights from the LangChain ecosystem. No action required.",
    },
    # ==================== MEDIUM (5) ====================
    {
        "expected": "medium",
        "from": "Jordan Lee <jordan.lee@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Question about next week's DSC 565 prompt engineering reading",
        "body": "Hey! Quick question—for the optional chain-of-thought paper listed on the syllabus for next week, did you understand how they measured self-consistency? No rush whenever you get a chance.",
    },
    {
        "expected": "medium",
        "from": "Maya Patel <maya.patel@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Forming a DSC 565 study group for the final exam",
        "body": "Hi everyone, since the final exam is still three weeks away, I wanted to see if anyone wants to meet once a week at the library to review RAG architectures and agent design patterns.",
    },
    {
        "expected": "medium",
        "from": "Liam O'Connor <liam.oconnor@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Chroma vs. FAISS for our DSC 565 final project?",
        "body": "Hey, as we start brainstorming ideas for our final project next month, do you have a preference between Chroma and FAISS for local vector storage? Let's chat about it during class next week.",
    },
    {
        "expected": "medium",
        "from": "Prof. Miller <prof.miller@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "DSC 565 Syllabus Update: Bonus Readings Posted",
        "body": "Hi class, I have uploaded two supplemental articles on structured outputs and Pydantic validation to Canvas for anyone interested in exploring the topic further over the next couple of weeks.",
    },
    {
        "expected": "medium",
        "from": "Samira Chen <samira.chen@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Notes from Tuesday's DSC 565 lecture on ReAct agents",
        "body": "Hey! I missed the first 10 minutes of Tuesday's lecture while parking. Could you share your notes on how the ReAct loop handles tool errors whenever you have some free time?",
    },
    # ==================== HIGH (5) ====================
    {
        "expected": "high",
        "from": "Alex Rivera <alex.rivera@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Need your RAG pipeline code before tomorrow's DSC 565 check-in",
        "body": "Hey, our team check-in with Prof. Miller is tomorrow at 10 AM and I still need to integrate your chunking and embedding script into our repo tonight. Can you push your code this evening?",
    },
    {
        "expected": "high",
        "from": "DSC 565 TA - Priya Nair <priya.nair@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Action Needed: Missing requirements.txt in Homework 3 Submission",
        "body": "Hi, I am grading Homework 3 today and your LangGraph script failed to run because requirements.txt wasn't included. Please reply with your dependency list by 5 PM tomorrow so I can grade it without a late penalty.",
    },
    {
        "expected": "high",
        "from": "Maya Patel <maya.patel@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "DSC 565 Lab 4 Due Tonight - Merge Conflict on Main",
        "body": "Hey, Lab 4 is due tonight at 11:59 PM and there's a merge conflict in agent.py between your tool definitions and mine. Can you hop on Discord in the next hour so we can resolve and submit?",
    },
    {
        "expected": "high",
        "from": "Prof. Miller <prof.miller@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "DSC 565 Midterm Project Proposal Due Tomorrow",
        "body": "Reminder: Your team's 2-page architectural proposal for the Generative AI application is due tomorrow at noon. Please ensure all team members have signed off on the evaluation metrics section.",
    },
    {
        "expected": "high",
        "from": "Jordan Lee <jordan.lee@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "Evaluation dataset needed for tomorrow morning's RAG demo",
        "body": "Hi! I'm running the faithfulness and context-recall benchmarks tonight so our slides are ready for tomorrow morning's class presentation. Could you send over the cleaned Q&A test pairs ASAP?",
    },
    # ==================== HIGHEST (5) ====================
    {
        "expected": "highest",
        "from": "Prof. Miller <prof.miller@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "URGENT: Your OpenAI API Key is Exposed in a Public GitHub Repo!",
        "body": "I was reviewing your DSC 565 project repository and noticed your live OPENAI_API_KEY is committed in plaintext inside .env! Revoke and rotate that key immediately before someone drains your billing account.",
    },
    {
        "expected": "highest",
        "from": "GitHub Secret Scanning <noreply@github.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "[ALERT] Exposed Anthropic & Pinecone API Keys Detected in dsc565-agent",
        "body": "CRITICAL SECURITY ALERT: Publicly accessible API credentials were detected in commit 8f3a91c of your public repository dsc565-agent. Revoke these keys immediately to prevent unauthorized usage.",
    },
    {
        "expected": "highest",
        "from": "OpenAI Billing Alert <noreply@tm.openai.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "URGENT: Hard Usage Limit Reached ($120.00 in 15 Minutes)",
        "body": "Your API organization has hit 100% of its hard spending limit due to rapid automated requests, and all API calls for your DSC 565 app are now failing. Check for an infinite agent loop or compromised key immediately.",
    },
    {
        "expected": "highest",
        "from": "Alex Rivera <alex.rivera@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "EMERGENCY: We Present in 10 Minutes and the Live Agent App Crashed!",
        "body": "Prof. Miller just called our group up next! The hosted Streamlit endpoint is throwing a 500 AuthenticationError and the demo won't load. Please check the environment variables right now!",
    },
    {
        "expected": "highest",
        "from": "Prof. Miller <prof.miller@school.com>",
        "to": "Emma Homburg <your.email@school.com>",
        "subject": "IMMEDIATE ACTION REQUIRED: Academic Integrity Flag on Final Submission",
        "body": "Your submitted DSC 565 codebase contains an identical commit history to another student's repository. You must meet with me in my office today at 2:00 PM or reply immediately before final grades are locked.",
    },
]

# --- Run All 25 Emails Through the Triage Router ---

passed_count = 0

for idx, email_item in enumerate(test_emails, start=1):
    user_prompt = triage_user_prompt.format(
        author=email_item["from"],
        to=email_item["to"],
        subject=email_item["subject"],
        email_thread=email_item["body"],
    )

    result = llm_router.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )

    is_match = result.classification == email_item["expected"]
    if is_match:
        passed_count += 1

    print("=" * 80)
    print(f"EMAIL #{idx} | Match: {'PASS' if is_match else 'FAIL'}")
    print(f"From:    {email_item['from']}")
    print(f"Subject: {email_item['subject']}")
    print(f"Text:    {email_item['body'].strip()}")
    print("-" * 80)
    print(f"Expected Category:      {email_item['expected']}")
    print(f"Agent's Classification: {result.classification}")
    print(f"Reasoning:              {result.reasoning}")

print("=" * 80)
print(f"\nSummary: {passed_count}/{len(test_emails)} emails classified into their intended category.")