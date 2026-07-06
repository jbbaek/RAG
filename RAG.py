import os
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

# =========================================================
# [1] 환경 설정
# =========================================================
PDF_PATH = "pdf 교재-파이썬 관련(25.09.29).pdf"   # 분석할 PDF 경로
DB_PATH = "faiss_index_python_v3"                   # 저장될 벡터 DB 폴더
EMBED_MODEL = "BAAI/bge-base-en-v1.5"               # 코드/문서 친화적 임베딩
LLM_MODEL = "llama3.2"                              # 오프라인 LLM
TOP_K = 10                                          # 검색할 chunk 개수

# =========================================================
# [2] 임베딩 모델 로드
# =========================================================
print("🔹 임베딩 모델 로드 중...")
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# =========================================================
# [3] 벡터 DB 생성 or 불러오기
# =========================================================
if os.path.exists(DB_PATH):
    print("기존 벡터 DB 불러오는 중...")
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
else:
    print("PDF 파일 로드 중...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    print("텍스트 분할 중...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    print(f"벡터 임베딩 생성 중... (총 {len(chunks)}개 청크)")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)
    print(f"새로운 벡터 DB 생성 완료 → '{DB_PATH}' 폴더에 저장됨")

print(f"[INFO] 총 {len(db.index_to_docstore_id)}개의 chunk 로드 완료")

# =========================================================
# [4] Llama 모델 초기화
# =========================================================
print("Llama 모델 초기화 중...")
llm = OllamaLLM(model=LLM_MODEL, temperature=0)
print("Llama 모델 준비 완료\n")

# =========================================================
# [5] 프롬프트 템플릿
# =========================================================
FIXED_PROMPT = """
You are a Python tutor who must answer **only using the provided document context**.

### STRICT RULES ###
1. You are forbidden from using any knowledge not found in the provided context.
2. If the answer cannot be derived directly from the context, respond exactly with: "모르겠습니다."
3. Do not add your own explanations or external examples.
4. Use Korean for explanations, but keep all function names, keywords, and code examples in English.
5. Use Markdown code blocks (```python ... ```).

### Document Context ###
{context}

### User Question ###
{question}
"""


# =========================================================
# [6] 출력 정리 함수
# =========================================================
def clean_output(answer: str) -> str:
    """불필요한 특수문자 제거 (코드 손상 방지 버전)"""
    return re.sub(r"[^\w\s가-힣.,()\n:`'\"#=/{}[\]-]", "", answer)

# =========================================================
# [7] 질의 응답 함수
# =========================================================
def answer_query(query: str) -> str:
    # 1. 벡터 검색
    docs = db.similarity_search(query, k=TOP_K)
    if not docs:
        return "모르겠습니다."

    # 2. 검색된 chunk 합치기 (너무 길면 일부만)
    context = "\n\n".join([d.page_content[:600] for d in docs])

    # 3. Llama 프롬프트 생성
    prompt = FIXED_PROMPT.format(context=context, question=query)

    # 4. 모델 호출
    try:
        response = llm.invoke(prompt)
        cleaned = clean_output(response.strip())

        # 의미 없는 짧은 응답 방지
        if "모르겠습니다" in cleaned and len(cleaned) < 30:
            return "문맥에 해당 내용이 없습니다. 다른 표현으로 질문해보세요."
        return cleaned

    except Exception as e:
        return f"오류 발생: {str(e)}"

# =========================================================
# [8] 메인 대화 루프
# =========================================================
print("한국어로 질문을 입력하세요. (종료: exit)\n")

while True:
    query = input("질문: ").strip()
    if query.lower() == "exit":
        print("프로그램을 종료합니다.")
        break

    answer = answer_query(query)
    print("\n답변:\n", answer)
    print("-" * 60)
