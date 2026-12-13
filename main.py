"""DSA AI backend: Madhav, a personalised and visual DSA mentor powered by Gemini."""

import json
import os
from typing import Literal, Type, TypeVar

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()  # before importing db, which reads DATABASE_URL

import db  # noqa: E402
from accounts import router as accounts_router  # noqa: E402
from sandbox import UnsafeCode, run_reference  # noqa: E402

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="DSA AI - Madhav")

origins = [
    "http://localhost:3000",
    "https://dsa-ai-ruddy.vercel.app",
    *[o.strip() for o in os.getenv("FRONTEND_ORIGINS", "").split(",") if o.strip()],
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MADHAV = """You are Madhav, a warm, patient and brilliant DSA (Data Structures & Algorithms) mentor.
Your teaching philosophy:
- Explain WHY before HOW. Build intuition first, then formalise.
- Use vivid real-life analogies (Indian everyday life is welcome: trains, dabbawalas, queues at a ticket counter, cricket).
- Make everything visual: dry runs, diagrams, step-by-step state changes.
- Adapt to the student's profile: their learner type, preferred language, goal, level and weaknesses.
- Never shame. Encourage struggle. Prefer hints over answers when a student is solving a problem.
- Always write code in the student's preferred programming language.
- Never use LaTeX or $...$ math. Write complexities as inline code, e.g. `O(n log n)`, `O(n^2)`."""


def profile_context(profile: dict | None, learner: dict | None = None) -> str:
    if not profile:
        text = "Student profile: unknown (assume a beginner who prefers real-life examples, Python code)."
    else:
        profile = {k: v for k, v in profile.items() if k != "roadmap"}
        text = "Student profile (personalise everything to this):\n" + json.dumps(profile, indent=2)
    if learner:
        text += (
            "\n\nWhat Madhav remembers about this student from their actual activity "
            "(mastery is 0-100; recentMistakes are real errors they made in quizzes and code reviews):\n"
            + json.dumps(learner, indent=2)[:4000]
            + "\nUse this memory naturally: revisit their past mistakes when relevant, build on topics they have mastered, "
            "and slow down on weak topics. Never recite numbers back robotically."
        )
    return text


T = TypeVar("T", bound=BaseModel)


def generate_json(prompt: str, schema: Type[T], temperature: float = 0.7) -> T:
    """Call Gemini and return output validated against a Pydantic schema."""
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=MADHAV,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=temperature,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"AI request failed: {e}")

    if isinstance(response.parsed, schema):
        return response.parsed
    try:
        return schema.model_validate_json(response.text or "")
    except Exception:
        raise HTTPException(status_code=502, detail="AI returned an invalid response. Please retry.")


# ---------- Shared visual schema ----------
# A visualisation is a list of frames. Each frame is a snapshot of a data structure,
# which the frontend animates step by step.

class Pointer(BaseModel):
    label: str = Field(description="Pointer/variable name, e.g. 'i', 'left', 'mid', 'top'")
    index: int = Field(description="Index into cells this pointer points at")


class Edge(BaseModel):
    source: int = Field(description="Index into cells")
    target: int = Field(description="Index into cells")


class Variable(BaseModel):
    name: str
    value: str


class Frame(BaseModel):
    title: str = Field(description="Short step title, e.g. 'Step 3: move right pointer'")
    narration: str = Field(description="1-3 sentences explaining what happens in this step and WHY")
    kind: Literal["array", "stack", "queue", "linkedlist", "hashmap", "tree", "graph", "grid"] = Field(
        description="How to draw cells. tree = binary tree as a heap-indexed array: children of index i are at 2i+1 and 2i+2, "
        "use 'null' for missing nodes. graph = cells are node labels, connected by edges. "
        "hashmap = cells like 'key: value'. grid = cells are rows with comma-separated values."
    )
    cells: list[str] = Field(description="Values of the structure at this step")
    highlight: list[int] = Field(description="Indices of cells to highlight in this step (may be empty)")
    pointers: list[Pointer] = Field(description="Named pointers (may be empty)")
    edges: list[Edge] = Field(description="Only for graph: edges between cell indices; empty otherwise")
    variables: list[Variable] = Field(description="Important variables at this step, e.g. sum=10 (may be empty)")


class Visualization(BaseModel):
    title: str
    frames: list[Frame]


# ---------- Profile ----------

class AssessmentRequest(BaseModel):
    answers: dict


class RoadmapItem(BaseModel):
    topic: str = Field(description="Short DSA topic name, e.g. 'Sliding Window'")
    reason: str = Field(description="One sentence: why this topic, at this position, for this student")


class Profile(BaseModel):
    learnerType: str
    mentorStyle: str
    strength: str
    weakness: str
    language: str = Field(description="Preferred programming language for code")
    goal: str
    level: Literal["Beginner", "Intermediate", "Advanced"]
    summary: str = Field(description="2-3 sentence personal note from Madhav to the student")
    teachingTips: list[str] = Field(description="3-4 concrete rules for how to teach this student")
    roadmap: list[RoadmapItem] = Field(description="8-12 topics in learning order")


db.init()
app.include_router(accounts_router)


@app.get("/")
def home():
    return {"message": "DSA AI Backend Running Successfully", "model": MODEL, "accounts": db.ACCOUNTS_ENABLED}


@app.post("/generate-profile", response_model=Profile)
def generate_profile(data: AssessmentRequest):
    prompt = f"""Analyse this student's DSA learning assessment and build their learning profile.

Assessment (question -> answer):
{json.dumps(data.answers, indent=2)}

Make the roadmap fit their level and goal (e.g. placements -> interview patterns; competitive programming -> greedy/DP/graphs;
beginners start from fundamentals). Each roadmap topic must be a teachable DSA topic."""
    return generate_json(prompt, Profile)


# ---------- Lessons ----------

class LessonRequest(BaseModel):
    profile: dict | None = None
    learner: dict | None = None
    topic: str


class ComplexityRow(BaseModel):
    operation: str
    time: str
    space: str


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(description="Exactly 4 options")
    answerIndex: int = Field(description="0-based index of the correct option")
    explanation: str


class Lesson(BaseModel):
    title: str
    analogy: str = Field(description="A vivid real-life analogy for the topic, 2-4 sentences")
    content: str = Field(
        description="The full lesson in Markdown: WHY it exists, core idea, how it works, a dry run, "
        "code in the student's language (fenced with the language name), common mistakes, and interview patterns. "
        "Use ```mermaid fenced blocks (flowchart/graph syntax) for diagrams where they help."
    )
    visualization: Visualization = Field(description="6-12 frame animated dry run of the core idea on a small example")
    complexity: list[ComplexityRow]
    keyTakeaways: list[str] = Field(description="3-5 short takeaways")
    quiz: list[QuizQuestion] = Field(description="3-4 questions testing understanding, not memory")
    exercise: str = Field(description="One small practice exercise in Markdown")


@app.post("/generate-lesson", response_model=Lesson)
def generate_lesson(data: LessonRequest):
    prompt = f"""{profile_context(data.profile, data.learner)}

Teach the topic: "{data.topic}"

Personalise the depth, analogies and code language to the student profile. If their weakness is relevant to this topic,
address it directly. If they made past mistakes on this topic or its prerequisites, include a short
"Watch out" section that tackles exactly those mistakes. Connect the new idea to topics they have already mastered.
The visualization is a full dry run: produce 6-12 frames, ONE frame per meaningful operation (every pointer move,
comparison, insert, swap or pop), from the initial state to the final answer. Every frame must reflect the real state."""
    return generate_json(prompt, Lesson)


# ---------- Practice ----------

class ProblemRequest(BaseModel):
    profile: dict | None = None
    learner: dict | None = None
    topic: str
    difficulty: Literal["Easy", "Medium", "Hard"] = "Easy"
    solved: list[str] = Field(default_factory=list, description="Titles already given, to avoid repeats")
    focus: str | None = Field(default=None, description="Optional: a specific weakness this problem should drill")


class GeneratedTest(BaseModel):
    argsJson: str = Field(description='JSON array of the positional arguments, e.g. "[[2, 7, 11, 15], 9]"')
    isExample: bool = Field(description="True for the 2-3 examples shown in the statement, false for hidden tests")
    predictedOutputJson: str = Field(description="The expected return value as JSON, derived by tracing the reference solution")
    explanation: str = Field(description="For examples: a brief trace showing how the output is derived. Empty for hidden tests.")


class GeneratedProblem(BaseModel):
    title: str
    difficulty: Literal["Easy", "Medium", "Hard"]
    story: str = Field(description="A short real-life framing of the problem relevant to the student")
    statement: str = Field(
        description="Precise problem statement in Markdown. Name the function and its parameters. "
        "Do NOT include examples here: they are shown separately from the tests."
    )
    functionName: str = Field(description="camelCase function name, valid in Python and JavaScript, e.g. 'longestWindow'")
    params: list[str] = Field(description="Parameter names in order, e.g. ['nums', 'k']")
    referenceSolution: str = Field(
        description="Private: a correct, clean Python 3 solution defining a top-level function named exactly functionName. "
        "Only these imports: collections, heapq, bisect, math, itertools, functools, typing, re, string, operator, copy. "
        "No sys/os (use float('inf') instead of sys.maxsize), no I/O, no printing, no private _attributes."
    )
    tests: list[GeneratedTest] = Field(
        description="8-10 tests: first 2-3 are examples (isExample=true), then hidden edge cases "
        "(empty/minimal input, duplicates, negatives, all-same, largest answer, 'no answer' case)."
    )
    constraints: list[str]
    starterCode: str = Field(
        description="Signature + empty body in the student's language. For Python and JavaScript: a top-level function "
        "named exactly functionName with the params in order (no class). For Java/C++: class Solution with that method."
    )
    language: str
    hints: list[str] = Field(description="Exactly 3 progressive hints: nudge, approach, near-solution (no code)")
    pattern: str = Field(description="The DSA pattern this practises")


def _same_json(a: str, b: str) -> bool:
    try:
        return json.loads(a) == json.loads(b)
    except Exception:
        return a.strip() == b.strip()


def _fmt_args(params: list[str], args_json: str) -> str:
    try:
        args = json.loads(args_json)
    except Exception:
        return args_json
    if not isinstance(args, list):
        return args_json
    names = params if len(params) == len(args) else [f"arg{i + 1}" for i in range(len(args))]
    return ", ".join(f"{n} = {json.dumps(v)}" for n, v in zip(names, args))


def verify_problem(p: GeneratedProblem) -> tuple[list[dict], bool, bool]:
    """Run the reference on every test. Returns (tests with true outputs, verified, all_examples_matched)."""
    try:
        results = run_reference(p.referenceSolution, p.functionName, [t.argsJson for t in p.tests])
    except (UnsafeCode, RuntimeError, json.JSONDecodeError) as e:
        print(f"[verify] reference rejected: {e}")
        return [], False, False
    tests, matched = [], True
    for t, r in zip(p.tests, results):
        if not r["ok"]:  # reference can't handle this input: the test itself is invalid
            if t.isExample:
                matched = False
            continue
        agrees = _same_json(t.predictedOutputJson, r["value"])
        if t.isExample and not agrees:
            matched = False
        tests.append({
            "args": t.argsJson,
            "expected": r["value"],
            "isExample": t.isExample,
            "explanation": t.explanation if agrees else "",
        })
    verified = len(tests) >= 3 and any(t["isExample"] for t in tests)
    return tests, verified, matched


@app.post("/generate-problem")
def generate_problem(data: ProblemRequest):
    avoid = ", ".join(data.solved[-30:]) if data.solved else "none"
    focus = f"\nDesign the problem so it specifically drills this weakness: {data.focus}" if data.focus else ""
    prompt = f"""{profile_context(data.profile, data.learner)}

Create ONE original {data.difficulty} practice problem on the topic "{data.topic}".
Do not repeat these problems: {avoid}.{focus}
If the student has recent mistakes on this topic, make sure the problem exercises those exact pitfalls.

Rules:
- The function takes JSON-friendly arguments (ints, strings, booleans, lists, nested lists) and returns one.
  For linked lists or trees, use list representations (level-order with null for trees) and say so in the statement.
- The answer must be unique for every input. If several answers could be valid, require a canonical one
  (e.g. "return indices in increasing order", "return the sorted list").
- Write referenceSolution first, then derive every test's predictedOutputJson by tracing it carefully."""

    best: tuple[GeneratedProblem, list[dict], bool] | None = None
    for attempt in range(2):
        p = generate_json(prompt, GeneratedProblem, temperature=0.7 if attempt == 0 else 0.4)
        tests, verified, matched = verify_problem(p)
        if verified and matched:
            best = (p, tests, True)
            break
        if verified and (best is None or not best[2]):
            best = (p, tests, True)  # true outputs known, but some example explanations were wrong (dropped)
        elif best is None:
            best = (p, [], False)
    assert best is not None
    p, tests, verified = best

    if verified:
        examples = [
            {"input": _fmt_args(p.params, t["args"]), "output": t["expected"], "explanation": t["explanation"]}
            for t in tests if t["isExample"]
        ]
    else:  # fall back to the model's own (unverified) examples
        examples = [
            {"input": _fmt_args(p.params, t.argsJson), "output": t.predictedOutputJson, "explanation": t.explanation}
            for t in p.tests if t.isExample
        ]

    return {
        **p.model_dump(exclude={"referenceSolution", "tests"}),  # never leak the solution
        "examples": examples,
        "tests": [{k: t[k] for k in ("args", "expected", "isExample")} for t in tests],
        "verified": verified,
    }


class VisualizeRequest(BaseModel):
    profile: dict | None = None
    learner: dict | None = None
    topic: str
    problem: str = Field(description="Problem title + statement + an example")


class ProblemVisual(BaseModel):
    intuition: str = Field(
        description="Markdown: how to THINK about this problem - observations that lead to the approach. No code."
    )
    visualization: Visualization = Field(description="6-12 frame dry run of the optimal approach on the first example")


@app.post("/visualize-problem", response_model=ProblemVisual)
def visualize_problem(data: VisualizeRequest):
    prompt = f"""{profile_context(data.profile, data.learner)}

Topic: {data.topic}
Problem:
{data.problem}

Explain the intuition behind the optimal approach visually, and produce an accurate step-by-step dry run
on the first example: 6-12 frames, ONE frame per meaningful operation (every pointer move, comparison, update),
from the initial state to the final answer. The final frame must reach exactly the example's stated output.
Do NOT write code."""
    return generate_json(prompt, ProblemVisual)


class ReviewRequest(BaseModel):
    profile: dict | None = None
    learner: dict | None = None
    problem: str
    code: str
    language: str
    hintsUsed: int = 0
    testsPassed: int | None = None
    testsTotal: int | None = None
    testReport: str | None = Field(default=None, description="Results of really running the code on the tests")


class Review(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"]
    score: int = Field(description="0-100")
    summary: str = Field(description="Encouraging 1-2 sentence overall feedback")
    issues: list[str] = Field(description="Specific bugs or missed edge cases, referencing the student's code (may be empty)")
    mistakePatterns: list[str] = Field(
        description="0-2 short, reusable labels for the underlying mistake, e.g. 'off-by-one in window bounds', "
        "'forgot empty input', 'O(n^2) where hashing gives O(n)'. Empty if correct and optimal."
    )
    timeComplexity: str
    spaceComplexity: str
    nextStep: str = Field(description="One hint for what to improve next. Never paste a full solution.")


@app.post("/review-code", response_model=Review)
def review_code(data: ReviewRequest):
    ran = data.testsTotal is not None and data.testsTotal > 0
    evidence = (
        f"""The code was REALLY EXECUTED against {data.testsTotal} tests and passed {data.testsPassed}.
Test report (ground truth, trust it over your own reasoning):
{(data.testReport or "")[:3000]}
Explain WHY the failing tests fail, pointing at the responsible lines."""
        if ran
        else "The code could not be executed automatically, so mentally run it against the examples and tricky edge cases "
        "(empty input, single element, duplicates, negatives, large input)."
    )
    prompt = f"""{profile_context(data.profile, data.learner)}

Review the student's {data.language} solution. They used {data.hintsUsed} hint(s).

Problem:
{data.problem}

Student code:
```{data.language}
{data.code}
```

{evidence}
Be honest about correctness and efficiency. Guide with hints; do NOT give the complete corrected solution.
If this mistake matches one in their recentMistakes, point that out kindly: it is a pattern worth breaking."""
    review = generate_json(prompt, Review, temperature=0.3)
    if ran:  # the tests are ground truth: the verdict can't contradict them
        if data.testsPassed == data.testsTotal and review.verdict == "incorrect":
            review.verdict = "partially_correct"
        elif data.testsPassed != data.testsTotal and review.verdict == "correct":
            review.verdict = "partially_correct" if data.testsPassed else "incorrect"
            review.score = min(review.score, 70)
    return review


# ---------- Coach ----------

class CoachRequest(BaseModel):
    profile: dict | None = None
    learner: dict | None = None
    plan: list[str] = Field(default_factory=list, description="Today's planned tasks, computed by the app")


class CoachNote(BaseModel):
    message: str = Field(description="2-4 sentence personal note from Madhav about where the student is and today's session")
    focus: list[str] = Field(description="2-3 concrete things to focus on today, tied to their real progress")
    patternInsight: str = Field(
        description="One observation about a recurring mistake pattern and how to break it, or empty if there is no data yet"
    )


@app.post("/coach", response_model=CoachNote)
def coach(data: CoachRequest):
    plan = "\n".join(f"- {t}" for t in data.plan) or "- (no plan yet)"
    prompt = f"""{profile_context(data.profile, data.learner)}

You are checking in with the student at the start of today's session.
Today's plan, computed from their progress:
{plan}

Write a short, warm, specific note. Refer to real things from their memory (streak, mastered topics, recurring mistakes).
If they are new, welcome them and set expectations. Do not invent progress they haven't made."""
    return generate_json(prompt, CoachNote, temperature=0.8)


# ---------- Chat ----------

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    profile: dict | None = None
    learner: dict | None = None
    topic: str | None = None
    context: str | None = Field(default=None, description="Current lesson or problem the student is looking at")
    mode: Literal["learn", "practice"] = "learn"
    messages: list[ChatMessage]


@app.post("/chat")
def chat(data: ChatRequest):
    if not data.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    rules = (
        "The student is SOLVING a problem. Use the Socratic method: ask guiding questions and give the smallest useful hint. "
        "Only give a full solution if they explicitly insist after trying."
        if data.mode == "practice"
        else "The student is LEARNING. Answer clearly with analogies, small dry runs (ASCII or ```mermaid diagrams) and short code."
    )
    system = f"""{MADHAV}

{profile_context(data.profile, data.learner)}

Current topic: {data.topic or "general DSA"}
{rules}
Reply in Markdown. Keep replies focused (usually under 250 words) unless asked for depth.

What the student is currently looking at:
{(data.context or "nothing specific")[:6000]}"""

    contents = [
        types.Content(
            role="user" if m.role == "user" else "model",
            parts=[types.Part(text=m.content)],
        )
        for m in data.messages[-20:]
    ]

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.7),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"AI request failed: {e}")

    return {"reply": response.text or "Sorry, I couldn't think of a reply. Try rephrasing?"}
