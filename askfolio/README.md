# AskFolio — AI 인터랙티브 포트폴리오 (FastAPI Cloud Run + GAS)

- `askfolio/server/`: Python FastAPI 백엔드 (`main.py`, `requirements.txt`, `Dockerfile`) → Google Cloud Run (`asia-northeast3`) 배포
- `askfolio/GAS/`: Google Apps Script 프론트엔드 (`code.gs`, `index.html`) → `PropertiesService('PYTHON_SERVER_URL')` 기반 연동
- 핵심 기능: 프로젝트/경력 쇼케이스, Gemini AI 챗봇(범위 외 질문 거절 가드레일), 방문자 문의, 관리자 이메일 화이트리스트 접근 제어
