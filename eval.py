
import os

from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_groq import ChatGroq

from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

load_dotenv()


# ==========================================
# 1. CUSTOM GROQ EVALUATION MODEL
# ==========================================

class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
            reasoning_effort="low",
            api_key=os.getenv("groq_api_key")
        )

    def load_model(self):
        return self.model

    def get_model_name(self):
        return "Groq GPT OSS 20B"

    def generate(
        self,
        prompt: str,
        schema: BaseModel = None
    ):
        model = self.load_model()

        if schema:
            structured_model = model.with_structured_output(
                schema
            )
            return structured_model.invoke(prompt)

        return model.invoke(prompt).content

    async def a_generate(
        self,
        prompt: str,
        schema: BaseModel = None
    ):
        model = self.load_model()

        if schema:
            structured_model = model.with_structured_output(
                schema
            )
            return await structured_model.ainvoke(prompt)

        response = await model.ainvoke(prompt)
        return response.content


# ==========================================
# 2. INITIALIZE EVALUATOR
# ==========================================

judge = GroqJudge()


# ==========================================
# 3. DEEPEVAL METRICS
# ==========================================

def get_metrics():

    return [
        FaithfulnessMetric(
            threshold=0.7,
            model=judge,
            include_reason=True
        ),

        AnswerRelevancyMetric(
            threshold=0.7,
            model=judge,
            include_reason=True
        ),

        ContextualRelevancyMetric(
            threshold=0.7,
            model=judge,
            include_reason=True
        )
    ]


# ==========================================
# 4. EVALUATION FUNCTION
# ==========================================

def evaluate_rag(
    question: str,
    answer: str,
    context: str
):

    if not answer.strip() or not context.strip():
        raise ValueError(
            "Answer and evaluation context cannot be empty."
        )

    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=[context]
    )

    metrics = get_metrics()

    results = {}

    for metric in metrics:

        metric.measure(test_case)

        results[metric.__class__.__name__] = {
            "score": float(metric.score),
            "passed": metric.is_successful(),
            "reason": metric.reason
        }

    return results
