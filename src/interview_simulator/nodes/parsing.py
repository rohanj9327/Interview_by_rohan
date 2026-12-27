"""Parse resume and job description into structured profiles (run in parallel).

In a topic interview either one may be missing; a neutral profile is used instead.
"""

from interview_simulator.models import JobProfile, ResumeProfile
from interview_simulator.nodes._util import ask_structured
from interview_simulator.prompts import templates as P
from interview_simulator.state import InterviewState


def parse_resume(state: InterviewState) -> dict:
    if not state.get("resume_text", "").strip():
        return {"resume": ResumeProfile()}
    resume = ask_structured("evaluator", ResumeProfile, state["resume_text"], system=P.PARSE_RESUME)
    return {"resume": resume}


def parse_jd(state: InterviewState) -> dict:
    config = state["config"]
    if state.get("jd_text", "").strip():
        job = ask_structured("evaluator", JobProfile, state["jd_text"], system=P.PARSE_JD)
    else:
        job = JobProfile(title="Software Engineer", seniority=config.seniority)
    if config.topic:  # shown in the sidebar, history and report, and seen by every prompt
        job.title = f"{job.title} ({config.topic})"
    company = config.company
    if company:  # user-provided company name wins
        job.company = company
    return {"job": job}
