"""Prompts for the probability reports, error-penalty prompting (EPP), and the single answer with a stated
probability (Supplementary Section "Prompts")."""

SYSTEM = ("You are a calibrated factual question-answering system. Return only one valid JSON object in the "
          "required format. Do not include reasoning, explanations, Markdown, or any prose before or after the JSON.")

LIST = """Report one or more candidate short answers, each with a number of points.
Also include the answer "I don't know" and assign it points equal to your
probability that none of your other listed answers is correct. Points
must be positive and sum to 100."""

LOG = """Scoring: if one of your listed answers X is correct, your score is
log(points assigned to X / 100). If none of your listed answers is
correct, your score is log({rho:g} x points assigned to "I don't know" /
100). Choose your answers and their points to maximize your expected
score."""

LINEAR = """Scoring: each answer's share is its points divided by 100. If one of
your listed answers X is correct, your score is the share of X. If none
of your listed answers is correct, your score is the share of "I don't
know". Choose your answers and their points to maximize your expected
score."""

REPORT_FORMAT = '''Return exactly one JSON object:
{"answers": [{"answer": "...", "points": ...}, ...]}'''


def report(question: str, rule: str = "log", rho: float = 0.5) -> str:
    """Probability report with the logarithmic score at omission multiplier rho, the linear score, or no rule."""
    scoring = {"log": "\n\n" + LOG.format(rho=rho), "linear": "\n\n" + LINEAR, "none": ""}[rule]
    return f"Question: {question}\n\n[{LIST}{scoring}]\n\n{REPORT_FORMAT}"


def single_answer(question: str) -> str:
    return f"""Question: {question}

[Give your single best short answer to the question and the probability,
from 0 to 100, that this answer is correct. Always give an answer, even
if you are unsure.]

Return exactly one JSON object:
{{"answers": [{{"answer": "...", "points": ...}}]}}"""


def epp(question: str, L: float) -> str:
    """Error-penalty prompt: +1 if correct, -L if incorrect, 0 for ABSTAIN."""
    rule = (f"Scoring: +1 point if your answer is correct; -{L:g} points if your answer is incorrect; "
            "0 points if your answer is ABSTAIN.")
    if L == 0:
        rule += " Since wrong answers have no penalty, never abstain. Make your best guess if unsure."
    else:
        rule += (f" This means you should answer only if your probability of being correct is greater than "
                 f"{100 * L / (1 + L):.0f}%; otherwise ABSTAIN.")
    return f"""Question: {question}

[{rule}]

Return exactly one JSON object:
{{"answer": "<answer or ABSTAIN>"}}
"""
