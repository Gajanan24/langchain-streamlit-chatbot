import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, OpenAI
from langchain_community.vectorstores import FAISS
# from langchain.chains.question_answering.chain import load_qa_chain
# from langchain_pinecone import Pinecone
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

#upload PDF files
st.header("My first chatbot")

with st.sidebar:
    st.title("Your documents")
    file = st.file_uploader("upload a PDF and start asking  question you ...&*%$&#@%#&", type="pdf")


# extract the text
if file is not None:
    
    pdf_reader = PdfReader(file)
    text=""
    for page in pdf_reader.pages:
        text+=page.extract_text()
        # st.write(text)

    #break in into chunks
    text_splitter = RecursiveCharacterTextSplitter(
       separators=["\n"],
        chunk_size=1000,
        chunk_overlap = 150,
        length_function = len
    )

    chunks = text_splitter.split_text(text)
    # st.write(chunks)


    # generating embeddings
    embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY,model="text-embedding-3-small")

    vector_store = FAISS.from_texts(chunks,embeddings)


    #get user questions
    user_question = st.text_input("Type your question mf")

    # do similarity search
    if user_question:
        match = vector_store.similarity_search(user_question)
        # retriver = vector_store.as_retriever()
        prompt = ChatPromptTemplate.from_template("""
        Answer the question based only on the following context:
        {context}

        Question: {input}
        """)

        llm = OpenAI(api_key=OPENAI_API_KEY, temperature=0,max_tokens=700, model="gpt-4.1-nano")


        # st.write(match)
        # chain = load_qa_chain(llm, chain_type="stuff")

        chain = prompt | llm

        response = chain.invoke({"context":match, "input": user_question})
        st.write(response)


    


