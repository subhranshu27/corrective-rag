from typing import List, TypedDict, Literal
from pydantic import BaseModel
import re,os



from langchain_groq import ChatGroq

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv
from langchain_tavily import TavilySearch
load_dotenv()


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0,api_key=os.getenv("groq_api_key"))
fast_llm=ChatGroq(model="openai/gpt-oss-20b",temperature=0,api_key=os.getenv("groq_api_key"),reasoning_effort="low")



class State(TypedDict):
    question: str
    docs: List[Document]
    

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    web_docs:List[Document]
    web_query:str
    
    answer: str

# <--------------- retrieval -------------------->
def retrieve_node(retriever,state: State) -> State:
    q = state["question"]
    return {"docs": retriever.invoke(q)}



class Docevalscore(BaseModel):
    scores:List[float]
 


UPPER_TH = 0.7
LOWER_TH = 0.3

# <--------------- evaluation prompt ----------------->
doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
    ("system",
     "Score each numbered chunk for relevance to the question, from 0.0 to 1.0.\n"
     "0.8-1.0: directly answers much of it. 0.4-0.7: partly useful. 0.0-0.2: irrelevant.\n"
     "Return exactly one score per chunk, in order."),
    ("human", "Question: {question}\n\nChunks:\n{chunks}"),
    ]
)

eval_chain= doc_eval_prompt | fast_llm.with_structured_output(Docevalscore,method="json_schema",strict=True).with_retry(stop_after_attempt=3)




# <-------------------- evaluation function --------------------->

def doc_eval(state: State):
    docs = state["docs"]
    chunks = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs))
    scores = eval_chain.invoke(
        {"question": state["question"], "chunks": chunks}).scores[:len(docs)]
    good = [d for d, s in zip(docs, scores) if s > LOWER_TH]

    if any(s >= UPPER_TH for s in scores):
        verdict = "CORRECT"
    elif not good:
        verdict = "INCORRECT"
    else:
        verdict = "AMBIGUOUS"
    return {"good_docs": good, "verdict": verdict, "reason": f"scores: {scores}"}
# <---------------- decompose into sentences -------------------->

def decompose(text:str)->List[str]:
    text=re.sub(r"\s+"," ",text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


# <------------ checking individual document ------------------->

class KeepIds(BaseModel):
    ids: List[int]

filter_chain = ChatPromptTemplate.from_messages([
    ("system", "Return the ids of the sentences that help answer the question."),
    ("human", "Question: {question}\n\nSentences:\n{sentences}"),
]) | fast_llm.with_structured_output(KeepIds,method="json_schema",strict=True).with_retry(stop_after_attempt=3)



# <-------------- refining ----------------------->

def refine(state: State):
    if state["verdict"] == "CORRECT":
        docs = state["good_docs"]
    elif state["verdict"] == "INCORRECT":
        docs = state["web_docs"]
    else:
        docs = state["good_docs"] + state["web_docs"]

    strips = decompose("\n\n".join(d.page_content for d in docs))
    kept = []
    if strips:
        numbered = "\n".join(f"{i}: {s}" for i, s in enumerate(strips))
        ids = filter_chain.invoke(
            {"question": state["question"], "sentences": numbered}).ids
        kept = [strips[i] for i in sorted(set(ids)) if 0 <= i < len(strips)]

    return {"strips": strips, "kept_strips": kept,
            "refined_context": "\n".join(kept)}

# < ------------ query-rewrite-chain ------------------>

class webquery(BaseModel):
    query:str



parser=PydanticOutputParser(pydantic_object=webquery)

rewrite_prompt=ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6-14 words).\n"
            "- If the question implies recency (e.g., recent/latest/last week/last month), "
            "add a constraint like (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return JSON only.\n\n"
            "{format_instructions}",   

        ),
        (
         "human", "Question: {question}"

        ),
    ]
).partial(format_instructions=parser.get_format_instructions())


rewrite_chain=rewrite_prompt | llm | parser



# < ----------------------- query rewrite ------------------->

def query_rewrite(state:State):
    out=rewrite_chain.invoke({"question":state['question']})
    return {"web_query":out.query}



# <-------------- web_search --------------->
tavily=TavilySearch(max_results=5)


def web_search(state:State):
    q = state.get("web_query") or state["question"] 
     
       # ✅ fallback if empty
    results = tavily.invoke({"query": q})['results']
    
    web_docs = []
    for r in results :
            
            title = r.get("title", "")
            url = r.get("url", "")
            content = r.get("content", "") or r.get("snippet", "")
            text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
            web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))
    
    return {"web_docs": web_docs}


# <--------------- answer generation ---------------------->
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
            "If the context is empty or insufficient, say: 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

answer_chain =answer_prompt | llm


def generate(state:State):
    out=answer_chain.invoke({"question":state['question'],"context":state['refined_context']})
    return {"answer":out.content}



# <---------------  routing ------------------>
# -----------------------------
# Routing
# CORRECT => refine
# INCORRECT / AMBIGUOUS => rewrite -> web_search -> refine -> generate
# -----------------------------
def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    else:
        return "rewrite_query"






