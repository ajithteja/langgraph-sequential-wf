from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()

class LLMState(TypedDict):
    question: str
    answer: str

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
)

def llm_qa(state: LLMState) -> LLMState:
    question = state['question']
    prompt = f'Answer the following question {question}'

    answer = llm.invoke(prompt).content
    state['answer'] = answer

    return state

graph = StateGraph(LLMState)

graph.add_node('llm_qa', llm_qa)


graph.add_edge(START, 'llm_qa')
graph.add_edge('llm_qa', END)


workflow = graph.compile()


initial_state = { 'question': 'What is difference between Generative AI and Agentic AI' }

res = workflow.invoke(initial_state)

print(res)