import time
import json
from typing import List
import boto3
from io import BytesIO
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader, UnstructuredMarkdownLoader, 
    UnstructuredExcelLoader, UnstructuredPowerPointLoader, UnstructuredCSVLoader, UnstructuredEPubLoader
)
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import random
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import tempfile

load_dotenv()

class CustomerRAG:
    def __init__(self, customer_id):
        self.customer_id = customer_id
        self.chroma_persist_dir = f"chroma_db_customer{customer_id}"
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=os.environ["GOOGLE_API_KEY2"])
        self.vectorstore = None
        self.s3_bucket = os.environ['AWS_S3_BUCKET_NAME']
        self.s3_client = boto3.client('s3')
        self.initialize_vectorstore()

    def initialize_vectorstore(self):
        if not os.path.exists(self.chroma_persist_dir):
            print("loading vectorstore from S3")
            self.load_vectorstore_from_s3()
        if os.path.exists(self.chroma_persist_dir):
            try:
                self.vectorstore = Chroma(
                    collection_name=f'customer_{self.customer_id}',
                    embedding_function=self.embeddings,
                    persist_directory=self.chroma_persist_dir
                )
                if self.vectorstore._collection.count() == 0:
                    print("Collection is empty. Consider loading documents.")   
            except Exception as e:
                print(f"Failed to load vectorstore locally: {e}")
                self.vectorstore = None
        else:
            print("Persist directory does not exist and failed to load from S3.")
            self.vectorstore = None

    def save_vectorstore_to_s3(self):
        if not self.vectorstore:
            print("No vectorstore to save.")
            return
        prefix = f'chroma_db_customer{self.customer_id}/'
        for root, _, files in os.walk(self.chroma_persist_dir):
            for file in files:
                local_path = os.path.join(root, file)
                relative_path = os.path.relpath(local_path, self.chroma_persist_dir)
                s3_key = prefix + relative_path.replace("\\", "/")
                self.s3_client.upload_file(local_path, self.s3_bucket, s3_key)

    def load_vectorstore_from_s3(self):
        prefix = f'chroma_db_customer{self.customer_id}/'
        paginator = self.s3_client.get_paginator('list_objects_v2')
        response_iterator = paginator.paginate(Bucket=self.s3_bucket, Prefix=prefix)

        objects = []
        for response in response_iterator:
            if 'Contents' in response:
                objects.extend(response['Contents'])

        if not objects:
            print("No vectorstore found in S3.")
            self.vectorstore = None
            return

        print(f"Found {len(objects)} objects in S3 under prefix '{prefix}':")
        for obj in objects:
            print(f"- {obj['Key']}")

        os.makedirs(self.chroma_persist_dir, exist_ok=True)
        for obj in objects:
            key = obj['Key']
            relative_path = os.path.relpath(key, prefix)
            local_path = os.path.join(self.chroma_persist_dir, relative_path)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            self.s3_client.download_file(self.s3_bucket, key, local_path)
        print(f"Vectorstore loaded from S3 under prefix {prefix}")

        self.vectorstore = Chroma(
            collection_name=f'customer_{self.customer_id}',
            embedding_function=self.embeddings,
            persist_directory=self.chroma_persist_dir
        )

    def get_retriever(self):
        if not self.vectorstore:
            self.initialize_vectorstore()
        if self.vectorstore is None or self.vectorstore._collection.count() == 0:
                self.load_documents()
        if not self.vectorstore or self.vectorstore._collection.count() == 0:
            raise ValueError("Vectorstore is empty. Please ensure documents are loaded properly.")
        return self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    def load_documents(self):
        loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": UnstructuredWordDocumentLoader,
            ".md": UnstructuredMarkdownLoader,
            ".xlsx": UnstructuredExcelLoader,
            ".pptx": UnstructuredPowerPointLoader,
            ".csv": UnstructuredCSVLoader,
            ".epub": UnstructuredEPubLoader,
        }

        prefix = f'Dataset_customer{self.customer_id}/'
        response = self.s3_client.list_objects_v2(Bucket=self.s3_bucket, Prefix=prefix)

        documents = []
        if 'Contents' in response:
            for obj in response['Contents']:
                key = obj['Key']
                file_extension = os.path.splitext(key)[1].lower()
                if file_extension in loaders:
                    obj_body = self.s3_client.get_object(Bucket=self.s3_bucket, Key=key)['Body'].read()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                        tmp_file.write(obj_body)
                        tmp_file_path = tmp_file.name
                    try:
                        loader = loaders[file_extension](tmp_file_path)
                        documents.extend(loader.load())
                    finally:
                        os.remove(tmp_file_path)
                elif file_extension == ".json":
                    obj_body = self.s3_client.get_object(Bucket=self.s3_bucket, Key=key)['Body'].read()
                    data = json.loads(obj_body.decode('utf-8'))
                    if isinstance(data, dict):
                        for entry in data.values():
                            if isinstance(entry, str):
                                doc = Document(page_content=entry, metadata={"source": key})
                                documents.append(doc)
                            elif isinstance(entry, dict) and 'content' in entry:
                                doc = Document(page_content=entry['content'], metadata={"source": key})
                                documents.append(doc)
                            else:
                                print(f"Unexpected format in {key}: {entry}")
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, str):
                                doc = Document(page_content=item, metadata={"source": key})
                                documents.append(doc)
                            elif isinstance(item, dict) and 'content' in item:
                                doc = Document(page_content=item['content'], metadata={"source": key})
                                documents.append(doc)
                            else:
                                print(f"Unexpected list item format in {key}: {item}")
                    else:
                        print(f"Unsupported JSON structure in {key}")
                else:
                    print(f"Unsupported file type: {file_extension} for file {key}")

        if not documents:
            print("No documents found to load.")
            return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=200, add_start_index=True)
        texts = text_splitter.split_documents(documents)

        if not self.vectorstore:
            self.vectorstore = Chroma(
                collection_name=f'customer_{self.customer_id}',
                embedding_function=self.embeddings,
                persist_directory=self.chroma_persist_dir
            )

        self.vectorstore.add_documents(texts)
        self.save_vectorstore_to_s3()


    def update_document_set(self, new_prefix):
        loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": UnstructuredWordDocumentLoader,
            ".md": UnstructuredMarkdownLoader,
            ".xlsx": UnstructuredExcelLoader,
            ".pptx": UnstructuredPowerPointLoader,
            ".csv": UnstructuredCSVLoader,
            ".epub": UnstructuredEPubLoader,
        }

        prefix = new_prefix
        response = self.s3_client.list_objects_v2(Bucket=self.s3_bucket, Prefix=prefix)
        new_documents = []

        if 'Contents' in response:
            for obj in response['Contents']:
                key = obj['Key']
                file_extension = os.path.splitext(key)[1].lower()
                if file_extension in loaders:
                    obj_body = self.s3_client.get_object(Bucket=self.s3_bucket, Key=key)['Body'].read()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                        tmp_file.write(obj_body)
                        tmp_file_path = tmp_file.name
                    try:
                        loader = loaders[file_extension](tmp_file_path)
                        new_documents.extend(loader.load())
                    finally:
                        os.remove(tmp_file_path)
                elif file_extension == ".json":
                    obj_body = self.s3_client.get_object(Bucket=self.s3_bucket, Key=key)['Body'].read()
                    data = json.loads(obj_body.decode('utf-8'))
                    if isinstance(data, dict):
                        for entry in data.values():
                            if isinstance(entry, str):
                                doc = Document(page_content=entry, metadata={"source": key})
                                new_documents.append(doc)
                            elif isinstance(entry, dict) and 'content' in entry:
                                doc = Document(page_content=entry['content'], metadata={"source": key})
                                new_documents.append(doc)
                            else:
                                print(f"Unexpected format in {key}: {entry}")
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, str):
                                doc = Document(page_content=item, metadata={"source": key})
                                new_documents.append(doc)
                            elif isinstance(item, dict) and 'content' in item:
                                doc = Document(page_content=item['content'], metadata={"source": key})
                                new_documents.append(doc)
                            else:
                                print(f"Unexpected list item format in {key}: {item}")
                    else:
                        print(f"Unsupported JSON structure in {key}")
                else:
                    print(f"Unsupported file type: {file_extension} for file {key}")

        if not new_documents:
            print(f"No new documents found in S3 prefix {prefix}")
            return

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1024, chunk_overlap=200, add_start_index=True
        )
        new_texts = text_splitter.split_documents(new_documents)

        if not new_texts:
            print("No text chunks created from documents.")
            return

        if not self.vectorstore:
            self.vectorstore = Chroma(
                collection_name=f'customer_{self.customer_id}',
                embedding_function=self.embeddings,
                persist_directory=self.chroma_persist_dir
            )

        self.vectorstore.add_documents(new_texts)
        self.save_vectorstore_to_s3()
        print(
            f"Added {len(new_texts)} new document chunks to the database for customer {self.customer_id}."
        )


class RAGChatbotManager:
    def __init__(self):
        self.customer_rags = {}

    def get_customer_rag(self, customer_id):
        if customer_id not in self.customer_rags:
            self.customer_rags[customer_id] = CustomerRAG(customer_id)
        return self.customer_rags[customer_id]

    def update_customer_dataset(self, customer_id, new_directory):
        customer_rag = self.get_customer_rag(customer_id)
        customer_rag.update_document_set(new_directory)


rag_manager = RAGChatbotManager()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", api_key=os.environ["GOOGLE_API_KEY2"], temperature=0.5)

template = """
You are an intelligent AI assistant focused on delivering precise, clear responses that combine reference information with essential context. Your responses should be concise yet complete.
RESPONSE APPROACH:

ANALYSIS

Extract core information from reference material
Focus on details directly relevant to the question
Consider key context from conversation history

RESPONSE STRUCTURE

Lead with a direct answer
Add critical context only when necessary

QUALITY FOCUS

Ensure factual accuracy
Use clear, simple language
Include numbers/data when relevant
Clarify complex terms immediately


DELIVERY STYLE

Professional yet approachable tone
Clear topic transitions
Bullet points for multiple items
Brief actionable conclusions

FORMAT:
REFERENCE: {context}
HISTORY: {history}
QUESTION: {query}
Key Rules:

Responses should not exceed 1-2 lines Maximum 
Break complex information into digestible points
End with a clear takeaway
Never reference source material directly
Add context only when it significantly aids understanding
If anything out of your scope comes up, politely respond with contact Information provided in the Reference Passage

Focus on delivering maximum value through minimal, well-structured content. Each word should serve a clear purpose in advancing understanding.
"""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

def generate_response(query, history, customer_id):
    try:
        retriever = get_retriever(customer_id)
    except ValueError as e:
        return str(e)

    def _combine_documents(docs):
        return format_docs(docs)
    
    rag_chain = (
        {
            "context": lambda x: _combine_documents(retriever.invoke(x["query"])),
            "query": RunnablePassthrough(),
            "history": RunnablePassthrough(),
        }
        | QA_CHAIN_PROMPT
        | model
        | StrOutputParser()
    )
    result = rag_chain.invoke(input={"query": query, "history": history})
    return result

def get_retriever(customer_id):
    customer_rag = rag_manager.get_customer_rag(customer_id)
    return customer_rag.get_retriever()
