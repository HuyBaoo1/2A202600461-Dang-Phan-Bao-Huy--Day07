from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        """
        Answer a question using RAG pattern.
        
        Steps:
        1. Retrieve top_k most relevant chunks from the knowledge base
        2. Build a context string from retrieved chunks
        3. Construct a prompt with the question and context
        4. Call the LLM with the prompt
        5. Return the generated answer
        """
        # 1. Retrieve relevant chunks
        retrieved = self.store.search(question, top_k=top_k)
        
        # 2. Build context from retrieved chunks
        context_parts = []
        for result in retrieved:
            content = result.get("content", "")
            if content:
                context_parts.append(content)
        
        context = "\n\n---\n\n".join(context_parts)
        
        # 3. Build prompt
        if context:
            prompt = f"""You are a helpful assistant. Answer the following question using the provided context.

Question: {question}

Context:
{context}

Answer:"""
        else:
            prompt = f"""You are a helpful assistant. Answer the following question.

Question: {question}

Answer:"""
        
        # 4. Call LLM
        answer = self.llm_fn(prompt)
        
        return answer