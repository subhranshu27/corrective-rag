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
    score:float
    reason:str


UPPER_TH = 0.7
LOWER_TH = 0.3

# <--------------- evaluation prompt ----------------->
doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

eval_chain= doc_eval_prompt | llm.with_structured_output(Docevalscore)




# <-------------------- evaluation function --------------------->

def doc_eval(state:State)->State:
    q=state['question']

    scores:List[float]=[]
    good:List[Document]=[]

    for d in state["docs"]:
        out=eval_chain.invoke({"question":q,"chunk":d.page_content})
        scores.append(out.score)

        if out.score > LOWER_TH:
            good.append(d)


    if any(s >UPPER_TH for s in scores):
            return{
                "good_docs":good,
                "verdict":"CORRECT",
                "reason":f"at least one retieved chunk scored > {UPPER_TH}"
            }

    if len(scores)>0  and all(s< LOWER_TH for s in scores):
            return{
                "good_docs":[],
                "verdict":"INCORRECT",
                "reason":f"all chunks scored < {LOWER_TH}"
            }

    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}",
    }

# <---------------- decompose into sentences -------------------->

def decompose(text:str)->List[str]:
    text=re.sub(r"\s+"," ",text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


# <------------ checking individual document ------------------->

class keep_or_drop(BaseModel):
    keep:bool


filter_prompt=ChatPromptTemplate.from_messages(
    [
        (    "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",),
        (
            "human", "Question: {question}\n\nSentence:\n{sentence}"
        )
    ]
)


filter_chain =filter_prompt | llm.with_structured_output(keep_or_drop)



# <-------------- refining ----------------------->

def refine(state:State):
    if state['verdict']=="CORRECT":
        useful_docs=state['good_docs']

    elif state['verdict']=="INCORRECT":
        useful_docs=state['web_docs']


    else:
        useful_docs= state['web_docs']+state['good_docs']

    context= "\n\n".join(d.page_content for d in useful_docs).strip()

    strips=decompose(context)

    kept:List[str]=[]
    q=state['question']


    for s in strips:
        if filter_chain.invoke({"question":q,"sentence":s}).keep:
            kept.append(s)

    refined_context = "\n".join(kept).strip()


    return{
        "strips":strips,
        "kept_strips":kept,
        "refined_context":refined_context

    }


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






