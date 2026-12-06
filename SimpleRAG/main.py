import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama,OllamaEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


# load_dotenv()

with open("documents/company.txt","r",encoding="utf=8") as file:
        text =file.read()

document = Document(page_content=text)


splitter = RecursiveCharacterTextSplitter(
        chunk_size = 200,
        chunk_overlap= 2
        
        )

chunks = splitter.split_documents([document])

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Local LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)
"""vector_db = FAISS.from_documents(chunks,embeddings) """

vector_db = InMemoryVectorStore(embedding=embeddings)

vector_db.add_documents(chunks)

# llm = ChatOllama(
#         model="gpt-4.1-mini",
#         temperature=0
# )

prompt = ChatPromptTemplate.from_template("""
            Answer the question using only the context below.

            If the answer is not available in the context,
            say "I don't know based on the provided document."

            Context:
            {context}

            Question:
            {question}
            """)

question = input("Ask Questions ?")


result = vector_db.similarity_search(question,k=2)

context = "\n".join(
        document.page_content for document in result
)


message = prompt.invoke({
        "context": context,
        "question" : question
})

response = llm.invoke(message)
print("\nQuestion:", question)
print("\nAnswer:", response.content)