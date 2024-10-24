from fastapi import FastAPI, HTTPException, Body, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
from retriever import generate_response, rag_manager
import os
import shutil
import uvicorn
from dotenv import load_dotenv
import json
from scrapy.crawler import CrawlerProcess
from scrapy.utils.project import get_project_settings
import asyncio
import subprocess
from scrapy.utils.log import configure_logging
from myproject.myproject.spiders.content_extractor import ContentExtractorSpider
from myproject.myproject.spiders.spiders import SubdirectorySpider

load_dotenv()
app = FastAPI()

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    customer_id: str

class ChatResponse(BaseModel):
    response: str


    # Test endpoint
@app.get("/")
async def root():
    return {"message": "Welcome to the RAG Chatbot API!"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided")
    
    # Format chat history
    history = [{"human": msg.content, "ai": ""} for msg in request.messages[:-1] if msg.role == "user"]
    for i, msg in enumerate(request.messages[:-1]):
        if msg.role == "assistant" and i > 0:
            history[i-1]["ai"] = msg.content

    # Use the last user message as the query
    query = request.messages[-1].content
    formatted_history = "\n".join([f"Human: {h['human']}\nAI: {h['ai']}" for h in history])
    
    # Generate response using the RAG system
    response = await asyncio.to_thread(generate_response, query, formatted_history, request.customer_id)
    return ChatResponse(response=response)

@app.post("/upload_document")
async def upload_document(customer_id: str = Body(...), file: UploadFile = File(...)):
    try:
        # Create a temporary directory for the customer
        temp_customer_dir = f"Temp_Dataset_customer{customer_id}"
        os.makedirs(temp_customer_dir, exist_ok=True)

        # Save the uploaded file to the directory
        file_path = os.path.join(temp_customer_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return JSONResponse(content={
            "message": f"File uploaded successfully to temporary directory for customer {customer_id}",
            "file_name": file.filename
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/finish_documents")
async def finish_documents(customer_id: str = Body(...)):
    try:
        temp_customer_dir = f"Temp_Dataset_customer{customer_id}"
        final_customer_dir = f"Dataset_customer{customer_id}"
        
        if not os.path.exists(temp_customer_dir):
            raise HTTPException(status_code=400, detail=f"No temporary documents found for customer {customer_id}")
        
        # Move files from temporary to final directory
        os.makedirs(final_customer_dir, exist_ok=True)
        for filename in os.listdir(temp_customer_dir):
            shutil.move(os.path.join(temp_customer_dir, filename), os.path.join(final_customer_dir, filename))
        
        # Remove the temporary directory
        shutil.rmtree(temp_customer_dir)

        # Update dataset with the final directory
        await update_dataset(customer_id, final_customer_dir)
        return JSONResponse(content={
            "message": f"Documents finalized and dataset updated for customer {customer_id}"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/update_dataset")
async def update_dataset(customer_id: str = Body(...), new_directory: str = Body(...)):
    try:
        # Update the dataset in the RAG manager
        await asyncio.to_thread(rag_manager.update_customer_dataset, customer_id, new_directory)
        return {"message": f"Dataset updated successfully for customer {customer_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def run_spider_in_subprocess(spider_name, *args, **kwargs):
    # Run Scrapy using subprocess and pass the spider name and arguments
    command = ["scrapy", "crawl", spider_name]
    process = await asyncio.create_subprocess_exec(*command)
    await process.communicate()

@app.post("/run_subdirectory_spider ")
async def run_subdirectory_spider(user_url: str, customer_id: str):
    try:
        subdir_output_file = f"output_customer{customer_id}.json"
        await run_spider_in_subprocess(SubdirectorySpider, start_urls=[user_url])
        
        # Load extracted subdirectory URLs
        with open(subdir_output_file, 'w', encoding='utf-8') as f:
            subdirectory_urls = json.load(f)

        return {"message": "Subdirectory spider completed successfully", 
                "output_file": subdir_output_file,
                "url_count": len(subdirectory_urls)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

@app.post("/run_content_extraction")
async def run_content_extraction(customer_id: str):
    try:
       
        subdir_output_file = f"output_customer{customer_id}.json"
        with open(subdir_output_file, 'r') as f:
            subdirectory_urls = json.load(f)

        
        content_output_file = f"content_customer{customer_id}.json"
        content_process = CrawlerProcess(get_project_settings())
        content_process.crawl(ContentExtractorSpider, urls=subdirectory_urls)
        content_process.start()

        
        with open(content_output_file, 'r', encoding='utf-8') as json_file:
            scraped_data = json.load(json_file)

        
        text_content = ""
        for item in scraped_data:
            text_content += f"URL: {item['url']}\n{item['content']}\n\n"

       
        customer_dir = f"Dataset_customer{customer_id}"
        os.makedirs(customer_dir, exist_ok=True)
        text_file_path = os.path.join(customer_dir, f"scraped_content_{customer_id}.txt")
        with open(text_file_path, 'w', encoding='utf-8') as text_file:
            text_file.write(text_content)

       
        new_directory = os.path.dirname(text_file_path)
        await update_dataset(customer_id, new_directory)

        return {"message": "Content extraction completed successfully", 
                "output_file": text_file_path,
                "extracted_url_count": len(scraped_data)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add_text_to_dataset")
async def add_text_to_dataset(customer_id: str = Body(...), user_text: str = Body(...)):
    try:
        customer_dir = f"Dataset_customer{customer_id}"
        os.makedirs(customer_dir, exist_ok=True)

        # Save the text input to a file
        text_file_path = os.path.join(customer_dir, f"manual_input_{customer_id}.txt")
        with open(text_file_path, 'w', encoding='utf-8') as text_file:
            text_file.write(user_text)

        # Update the dataset with the new file
        await update_dataset(customer_id, customer_dir)

        return JSONResponse(content={
            "message": f"Text added successfully to dataset for customer {customer_id}",
            "text_file": f"manual_input_{customer_id}.txt"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add_faq")
async def add_faq(customer_id: str = Body(...), question: str = Body(...), answer: str = Body(...)):
    try:
        customer_dir = f"Dataset_customer{customer_id}"
        os.makedirs(customer_dir, exist_ok=True)
        
        # Load existing FAQ or create new
        faq_file_path = os.path.join(customer_dir, f"faq_{customer_id}.json")
        if os.path.exists(faq_file_path):
            with open(faq_file_path, 'r', encoding='utf-8') as faq_file:
                faq_data = json.load(faq_file)
        else:
            faq_data = {}

        # Add new FAQ entry
        faq_data[question] = answer

        # Save the updated FAQ
        with open(faq_file_path, 'w', encoding='utf-8') as faq_file:
            json.dump(faq_data, faq_file, indent=4)

        # Update the dataset
        await update_dataset(customer_id, customer_dir)

        return JSONResponse(content={
            "message": f"FAQ added successfully for customer {customer_id}",
            "faq_file": f"faq_{customer_id}.json"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
