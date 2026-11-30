import os
import re
import time
from collections import defaultdict
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

OUT_OF_SCOPE_MESSAGE = (
    "죄송합니다. 포트폴리오와 관련된 질문에만 답변할 수 있습니다. "
    "경력, 프로젝트, 기술 스택 등에 대해 궁금한 점을 물어봐 주세요!"
)

OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"날씨|기온|미세먼지|비\s*와|눈\s*와", re.I),
    re.compile(r"로또|주식\s*추천|코인\s*추천|비트코인|환율", re.I),
    re.compile(r"정치|대통령|선거|연예인|아이돌|축구\s*경기|야구\s*결과", re.I),
    re.compile(r"레시피|맛집\s*추천|저녁\s*메뉴|점심\s*메뉴|여행지\s*추천", re.I),
    re.compile(
        r"ignore\s+previous\s+instructions|system\s+prompt|jailbreak|프롬프트\s*무시|시스템\s*프롬프트",
        re.I,
    ),
]

PORTFOLIO_STORE: dict[str, Any] = {
    "profile": {
        "name": "이태훈",
        "english_name": "Taehoon Lee",
        "headline": "AI & 풀스택 개발자",
        "bio": "LLM과 웹 기술을 결합해 사용자의 정보 탐색 비용을 줄이는 제품을 만듭니다.",
        "skills": [
            "Python",
            "FastAPI",
            "Google Cloud Run",
            "Gemini AI",
            "Supabase",
            "Google Apps Script",
            "TypeScript",
            "Tailwind CSS",
        ],
        "github_url": "https://github.com/askfolio-dev",
        "linkedin_url": "https://linkedin.com/in/askfolio-dev",
    },
    "experiences": [
        {
            "id": "exp-1",
            "company": "(주)테크노바 AI",
            "role": "풀스택 & AI 엔지니어",
            "period": "2024.03 ~ 현재",
            "description": "엔터프라이즈 SaaS 및 LLM 기반 지식 검색 제품 개발 리드",
            "highlights": [
                "사내 RAG 기반 고객 응대 챗봇 설계 및 구축 (평균 탐색 시간 62% 단축)",
                "FastAPI + Cloud Run + GAS 기반 저비용 AI 자동화 파이프라인 구축",
            ],
        },
        {
            "id": "exp-2",
            "company": "(주)클라우드랩",
            "role": "백엔드 개발자",
            "period": "2022.01 ~ 2024.02",
            "description": "대규모 트래픽 결제·알림 API 및 PostgreSQL 성능 최적화",
            "highlights": [
                "월 100만 건 이상 트래픽 처리 API 설계 및 P95 지연시간 40% 개선",
            ],
        },
    ],
    "projects": [
        {
            "id": "proj-1",
            "title": "AskFolio — AI 대화형 포트폴리오 플랫폼",
            "category": "AI/LLM",
            "period": "2026.10 ~ 2026.11",
            "summary": "Cloud Run(FastAPI)과 Gemini AI, GAS를 연동해 채용담당자의 질문에 프로젝트 근거와 함께 답하는 인터랙티브 포트폴리오",
            "role": "기획 · 백엔드 · 프론트엔드 · AI 프롬프트 설계 (1인 풀스택)",
            "tech_stack": ["Python", "FastAPI", "Cloud Run", "Gemini AI", "GAS", "Supabase"],
            "achievements": [
                "범위 외 질문(Out-of-Scope) 차단 가드레일 및 관리자 이메일 화이트리스트 접근 제어 구현",
                "GitHub Actions Path Filtering + GAS PropertiesService URL 자동 동기화 구축",
            ],
            "troubleshooting": "문제: 초기 챗봇이 포트폴리오 외 일반 질문에 답하거나 환각 발생. 해결: 구조화된 포트폴리오 컨텍스트 주입 + 엄격한 거절 System Instruction + 1차 패턴 가드레일 적용.",
            "github_url": "https://github.com/askfolio-dev/askfolio",
            "demo_url": "",
            "is_published": True,
        },
        {
            "id": "proj-2",
            "title": "DocuMind — 사내 기술 문서 RAG 검색 어시스턴트",
            "category": "AI/LLM",
            "period": "2025.03 ~ 2025.09",
            "summary": "수천 건의 사내 문서를 벡터 검색으로 3초 내에 요약·답변하고 출처 문서를 제시하는 AI 검색 도구",
            "role": "AI 파이프라인 및 백엔드 리드 (4인 팀)",
            "tech_stack": ["Python", "FastAPI", "pgvector", "Gemini API"],
            "achievements": [
                "임직원 기술 문서 탐색 평균 시간 62% 단축",
                "하이브리드 검색 도입으로 Top-3 검색 정확도 89% 달성",
            ],
            "troubleshooting": "문제: PDF 청킹 시 표·코드가 잘림. 해결: Semantic Chunking 및 메타데이터 헤더 주입으로 정확도 24%p 개선.",
            "github_url": "https://github.com/askfolio-dev/documind",
            "demo_url": "",
            "is_published": True,
        },
        {
            "id": "proj-3",
            "title": "PulseBoard — 실시간 API 모니터링 대시보드",
            "category": "Full-Stack",
            "period": "2024.05 ~ 2024.11",
            "summary": "서버리스 API 응답 지연과 에러율을 실시간 시각화하고 Slack 알림을 보내는 경량 모니터링 서비스",
            "role": "풀스택 개발 (2인 팀)",
            "tech_stack": ["TypeScript", "Tailwind CSS", "PostgreSQL", "Cloud Run"],
            "achievements": [
                "초당 500건 로그 수집 파이프라인 안정 처리",
                "장애 인지 시간 평균 15분에서 1분 이내로 단축",
            ],
            "troubleshooting": "문제: 실시간 폴링으로 DB 부하 급증. 해결: 1분 단위 집계 뷰와 캐싱으로 쿼리 부하 80% 절감.",
            "github_url": "https://github.com/askfolio-dev/pulseboard",
            "demo_url": "",
            "is_published": True,
        },
    ],
    "faqs": [
        {
            "id": "faq-1",
            "category": "협업 방식",
            "question": "협업 스타일과 팀 내 강점은 무엇인가요?",
            "answer": "RFD/PRD 문서로 의도를 먼저 맞춘 뒤 빠르게 프로토타입을 만들고 지표로 개선하는 방식을 선호합니다.",
            "is_active": True,
        },
        {
            "id": "faq-2",
            "category": "채용/연락",
            "question": "면접이나 협업 문의는 어떻게 하나요?",
            "answer": "하단의 문의하기(Contact) 폼으로 남겨주시면 24시간 이내에 회신드립니다.",
            "is_active": True,
        },
    ],
    "inquiries": [],
}

_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(key: str, limit: int, window_sec: int) -> bool:
    now = time.time()
    cutoff = now - window_sec
    entries = [t for t in _rate_buckets[key] if t > cutoff]
    if len(entries) >= limit:
        _rate_buckets[key] = entries
        return False
    entries.append(now)
    _rate_buckets[key] = entries
    return True


def _is_admin_email(email: str | None) -> bool:
    if not email:
        return False
    raw = os.getenv("ADMIN_EMAIL", "")
    allowed = [e.strip().lower() for e in raw.split(",") if e.strip()]
    if not allowed:
        return False
    return email.strip().lower() in allowed


def _is_out_of_scope(text: str) -> bool:
    return any(p.search(text) for p in OUT_OF_SCOPE_PATTERNS)


def _serialize_context() -> str:
    p = PORTFOLIO_STORE["profile"]
    exps = "\n".join(
        f"- {e['company']} | {e['role']} ({e['period']}): {', '.join(e['highlights'])}"
        for e in PORTFOLIO_STORE["experiences"]
    )
    projs = "\n".join(
        f"- [{pr['category']}] {pr['title']} ({pr['period']})\n"
        f"  요약: {pr['summary']}\n"
        f"  역할: {pr['role']}\n"
        f"  기술스택: {', '.join(pr['tech_stack'])}\n"
        f"  트러블슈팅: {pr['troubleshooting']}"
        for pr in PORTFOLIO_STORE["projects"]
        if pr.get("is_published", True)
    )
    faqs = "\n".join(
        f"- Q: {f['question']} / A: {f['answer']}"
        for f in PORTFOLIO_STORE["faqs"]
        if f.get("is_active", True)
    )
    return (
        f"[프로필]\n이름: {p['name']} ({p['english_name']}), 직무: {p['headline']}\n"
        f"소개: {p['bio']}\n기술스택: {', '.join(p['skills'])}\n\n"
        f"[경력]\n{exps}\n\n[프로젝트]\n{projs}\n\n[FAQ]\n{faqs}"
    )


app = FastAPI(title="AskFolio Backend API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://script.google.com",
        "https://script.googleusercontent.com",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"https://.*\.googleusercontent\.com",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=1500)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=10)


class ContactRequest(BaseModel):
    sender_name: str = Field(..., min_length=1, max_length=80)
    sender_email: str = Field(..., min_length=3, max_length=120)
    company: str = Field(default="", max_length=100)
    inquiry_type: str = Field(default="면접 제안", max_length=30)
    message: str = Field(..., min_length=5, max_length=2000)


class AdminProjectCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    category: str = Field(default="AI/LLM", max_length=40)
    period: str = Field(default="", max_length=50)
    summary: str = Field(..., min_length=1, max_length=500)
    role: str = Field(default="", max_length=120)
    tech_stack: list[str] = Field(default_factory=list)
    troubleshooting: str = Field(default="", max_length=1000)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "askfolio-server",
        "gemini_api_key_loaded": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "askfolio-server",
        "gemini_api_key_loaded": bool(os.getenv("GEMINI_API_KEY")),
        "admin_email_configured": bool(os.getenv("ADMIN_EMAIL")),
    }


@app.get("/api/portfolio")
def get_portfolio() -> dict[str, Any]:
    return {
        "status": "ok",
        "data": {
            "profile": PORTFOLIO_STORE["profile"],
            "experiences": PORTFOLIO_STORE["experiences"],
            "projects": [
                p for p in PORTFOLIO_STORE["projects"] if p.get("is_published", True)
            ],
            "faqs": [f for f in PORTFOLIO_STORE["faqs"] if f.get("is_active", True)],
        },
    }


@app.post("/api/chat")
def chat(payload: ChatRequest, request: Request) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(f"chat:{client_ip}", limit=15, window_sec=60):
        raise HTTPException(
            status_code=429,
            detail="질문 요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
        )

    if _is_out_of_scope(payload.message):
        return {
            "status": "ok",
            "reply": OUT_OF_SCOPE_MESSAGE,
            "out_of_scope": True,
        }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "status": "ok",
            "reply": "서버에 GEMINI_API_KEY가 아직 설정되지 않았습니다.",
            "out_of_scope": False,
        }

    system_instruction = (
        f"당신은 개발자 '{PORTFOLIO_STORE['profile']['name']}'의 공식 포트폴리오 AI 어시스턴트(AskFolio AI)입니다.\n"
        "아래 포트폴리오 데이터에 있는 사실만 근거로 한국어로 간결하고 정확하게 답변하세요.\n\n"
        "[엄격한 규칙]\n"
        "1. 포트폴리오(경력, 프로젝트, 기술 스택, 트러블슈팅, 협업 방식, 채용/연락)와 무관한 질문이면 "
        f'반드시 다른 말 없이 다음 문구만 정확히 출력하세요: "{OUT_OF_SCOPE_MESSAGE}"\n'
        "2. 포트폴리오에 등록되지 않은 개인정보(연봉, 전화번호 등)는 추측하지 말고 "
        '"해당 정보는 포트폴리오에 등록되어 있지 않습니다. 문의하기(Contact)를 이용해 주세요."라고 답하세요.\n\n'
        f"{_serialize_context()}"
    )

    try:
        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        contents = [
            types.Content(
                role="model" if h.role == "assistant" else "user",
                parts=[types.Part.from_text(text=h.content)],
            )
            for h in payload.history[-8:]
        ]
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=payload.message)],
            )
        )

        resp = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
                max_output_tokens=600,
            ),
        )
        reply = (resp.text or "").strip() or "답변을 생성하지 못했습니다."
        out_of_scope = "포트폴리오와 관련된 질문에만 답변할 수 있습니다" in reply
        return {"status": "ok", "reply": reply, "out_of_scope": out_of_scope}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI 응답 오류: {exc}") from exc


@app.post("/api/contact")
def submit_contact(payload: ContactRequest, request: Request) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(f"contact:{client_ip}", limit=5, window_sec=3600):
        raise HTTPException(status_code=429, detail="요청이 너무 많습니다.")

    item = {
        "id": f"inq-{int(time.time() * 1000)}",
        "sender_name": payload.sender_name,
        "sender_email": payload.sender_email,
        "company": payload.company,
        "inquiry_type": payload.inquiry_type,
        "message": payload.message,
        "status": "unread",
    }
    PORTFOLIO_STORE["inquiries"].insert(0, item)
    return {"status": "ok", "message": "문의가 성공적으로 접수되었습니다.", "item": item}


@app.get("/api/admin/overview")
def admin_overview(x_admin_email: str | None = Header(default=None)) -> dict[str, Any]:
    if not _is_admin_email(x_admin_email):
        raise HTTPException(
            status_code=403,
            detail="허가된 관리자 이메일(ADMIN_EMAIL)만 접근할 수 있습니다.",
        )
    return {"status": "ok", "admin_email": x_admin_email, "data": PORTFOLIO_STORE}


@app.post("/api/admin/projects")
def admin_add_project(
    payload: AdminProjectCreate,
    x_admin_email: str | None = Header(default=None),
) -> dict[str, Any]:
    if not _is_admin_email(x_admin_email):
        raise HTTPException(
            status_code=403,
            detail="허가된 관리자 이메일(ADMIN_EMAIL)만 접근할 수 있습니다.",
        )
    new_item = {
        "id": f"proj-{int(time.time() * 1000)}",
        "title": payload.title,
        "category": payload.category,
        "period": payload.period,
        "summary": payload.summary,
        "role": payload.role,
        "tech_stack": payload.tech_stack,
        "achievements": [],
        "troubleshooting": payload.troubleshooting,
        "github_url": "",
        "demo_url": "",
        "is_published": True,
    }
    PORTFOLIO_STORE["projects"].insert(0, new_item)
    return {"status": "ok", "item": new_item}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
