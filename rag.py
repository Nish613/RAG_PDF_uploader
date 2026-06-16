from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

from database import get_retriever

load_dotenv()

_model = None

def get_model():
    global _model
    if _model is None:
        _model = ChatMistralAI(model="mistral-medium-3-5")
    return _model


PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a helpful AI assistant. "
        "Use only the provided context to answer the question. "
        "If you can't find the answer in the provided context, reply: "
        "'I don't know based on the provided document.'"
    )),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])


def ask_question(question: str) -> str:
    retriever = get_retriever()
    if retriever is None:
        return "No document has been indexed yet."

    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = PROMPT.invoke({
        "context": context,
        "question": question
    })

    model = get_model()
    response = model.invoke(final_prompt)
    return response.content
