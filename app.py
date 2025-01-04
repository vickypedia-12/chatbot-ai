import boto3
from fastapi import FastAPI, HTTPException, Body, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
from typing import List
from retriever import generate_response, rag_manager
import os
import shutil
import logging
import tempfile
from dotenv import load_dotenv
import uvicorn
import asyncio
import json
from myproject.myproject.spiders.content_extractor import ContentExtractorSpider
from myproject.myproject.spiders.subdirectory_spider import SubdirectorySpider
import subprocess
from Agents import get_agentic_reply
load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# asyncioreactor.install()
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    customer_id: str

class ChatResponse(BaseModel):
    response: str

class ContentExtractionRequest(BaseModel):
    customer_id: str

s3 = boto3.client('s3')
bucket_name = os.environ['AWS_S3_BUCKET_NAME'] 

@app.get("/")
async def root():
    return {"message": "Welcome to the API"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided")
    
    history = [{"human": msg.content, "ai": ""} for msg in request.messages[:-1] if msg.role == "user"]
    for i, msg in enumerate(request.messages[:-1]):
        if msg.role == "assistant" and i > 0:
            history[i-1]["ai"] = msg.content
    
    query = request.messages[-1].content
    formatted_history = "\n".join([f"Human: {h['human']}\nAI: {h['ai']}" for h in history])
    
    response = generate_response(query, formatted_history, request.customer_id)
    return ChatResponse(response=response)

@app.post("/upload_document")
async def upload_document(customer_id: str = Body(...), file: UploadFile = File(...)):
    try:
        s3 = boto3.client('s3')
        bucket_name = os.environ['AWS_S3_BUCKET_NAME'] 
        key = f'Temp_Dataset_customer{customer_id}/{file.filename}'

        s3.upload_fileobj(file.file, bucket_name, key)
        
        return JSONResponse(content={
            "message": f"File uploaded successfully {customer_id}",
            "file_name": file.filename
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/finish_documents")
def finish_documents(customer_id: str = Body(...)):
    try:
        
        temp_prefix = f'Temp_Dataset_customer{customer_id}/'
        final_prefix = f'Dataset_customer{customer_id}/'

        response = s3.list_objects_v2(Bucket=bucket_name, Prefix=temp_prefix)
        if 'Contents' not in response:
            raise HTTPException(status_code=400, detail=f"No temporary documents found for customer {customer_id}")

        with tempfile.TemporaryDirectory() as temp_dir:
            for obj in response['Contents']:
                key = obj['Key']
                file_name = key.split('/')[-1]
                temp_file_path = os.path.join(temp_dir, file_name)


                s3.download_file(bucket_name, key, temp_file_path)


                new_key = key.replace(temp_prefix, final_prefix)
                s3.upload_file(temp_file_path, bucket_name, new_key)

                # Delete the temporary object
                s3.delete_object(Bucket=bucket_name, Key=key)

        
        _update_dataset(customer_id, final_prefix)
        return JSONResponse(content={
            "message": f"Documents processed for customer {customer_id}"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def _update_dataset(customer_id: str, new_prefix: str):
    try:
        print(f"Updating dataset for customer_id: {customer_id}, new_prefix: {new_prefix}")
        local_customer_dir = f"Dataset_customer{customer_id}"
        s3_customer_prefix = f'Dataset_customer{customer_id}/'
        for root, _, files in os.walk(local_customer_dir):
            for file in files:
                local_path = os.path.join(root, file)
                relative_path = os.path.relpath(local_path, local_customer_dir)
                s3_key = os.path.join(s3_customer_prefix, relative_path)
                s3.upload_file(local_path, bucket_name, s3_key)
        rag_manager.update_customer_dataset(customer_id, new_prefix)
        print(f"Dataset updated successfully for customer {customer_id}")
    except Exception as e:
        raise Exception(f"Failed to update dataset: {str(e)}")

@app.post("/update_dataset")
def update_dataset(customer_id: str):
    try:
        new_prefix = f"Dataset_customer{customer_id}"
        _update_dataset(customer_id, new_prefix)
        return JSONResponse(content={
            "message": f"Dataset updated successfully for customer {customer_id}"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/run_subdirectory_spider")
async def run_subdirectory_spider(user_url: str = Body(...), customer_id: str = Body(...)):
    subdir_output_file = f"output_customer{customer_id}.json"

    try:    
        source_path = os.path.join("myproject", f"{subdir_output_file}")
        destination_path = os.path.join(os.path.dirname(__file__), f"{subdir_output_file}")

        if os.path.exists(subdir_output_file):
            os.remove(subdir_output_file)

        if os.path.exists(source_path):
            os.remove(source_path)

        subprocess.call([
            'scrapy', 'crawl', 'subdir_spider',
            '-a', f'start_url={user_url}',
            '-o', f'{subdir_output_file}'
        ], cwd=r'myproject')
        
        if not os.path.exists(source_path):
            raise Exception(f"Spider did not create the expected output file: {source_path}")

        shutil.move(source_path, destination_path)

        with open(subdir_output_file, 'r') as f:
            subdirectory_urls = json.load(f)
            
        formatted_urls = [entry["url"] for entry in subdirectory_urls]

        with open(subdir_output_file, 'w', encoding='utf-8') as f:
            json.dump(formatted_urls, f, ensure_ascii=False, indent=4)

        customer_dir = f"Dataset_customer{customer_id}"
        os.makedirs(customer_dir, exist_ok=True)

        with open(subdir_output_file, 'r') as f:
            subdirectory_urls = json.load(f)


        destination_path = os.path.join(customer_dir, subdir_output_file)
        shutil.move(subdir_output_file, destination_path)

        return {
            "message": "Subdirectory spider completed successfully",
            "output_file": subdir_output_file,
            "subdirectory_urls": subdirectory_urls,
            "url_count": len(subdirectory_urls)
        }
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/run_content_extraction")
async def run_content_extraction(customer_id: str = Body(...), urls: List[str] = Body(...)):
    
    urlsList = urls
    content_output_file =  f"content_customer{customer_id}.json"
    with open(content_output_file, 'w') as f:
        pass
    try: 

        subprocess.call([
            'scrapy', 'crawl', 'content_extractor',
            '-a', f'urls={",".join(urlsList)}',
            '-o', f'{content_output_file}'
        ], cwd=r'myproject')
        source_path = os.path.join("myproject", f"{content_output_file}")
        destination_path = os.path.join(os.path.dirname(__file__), f"{content_output_file}")
                  
        shutil.move(source_path, destination_path)

        with open(content_output_file, 'r', encoding='utf-8') as json_file:
            scraped_data = json.load(json_file)

        sanitized_data = []
        for entry in scraped_data:
            if isinstance(entry, dict):
                sanitized_entry = {}
                for key, value in entry.items():
                    if isinstance(value, str):
                        sanitized_value = value.replace('\t', ' ').replace('\n', ' ').strip()
                        sanitized_entry[key] = sanitized_value
                    else:
                        sanitized_entry[key] = value
                sanitized_data.append(sanitized_entry)
            elif isinstance(entry, str):
                sanitized_entry = entry.replace('\t', ' ').replace('\n', ' ').strip()
                sanitized_data.append(sanitized_entry)
            else:
                sanitized_data.append(entry)

        with open(destination_path, 'w', encoding='utf-8') as json_file:
            json.dump(sanitized_data, json_file, ensure_ascii=False, indent=4)

        customer_dir = f"Dataset_customer{customer_id}"
        os.makedirs(customer_dir, exist_ok=True)

        destination_path = os.path.join(customer_dir, content_output_file)
        shutil.move(content_output_file, destination_path)

        _update_dataset(customer_id, customer_dir)

        return {
            "message": "Content extraction completed successfully",
        }
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add_text_to_dataset")
async def add_text_to_dataset(customer_id: str = Body(...), user_text: str = Body(...)):
    try:
        s3 = boto3.client('s3')
        bucket_name = os.environ['AWS_S3_BUCKET_NAME']
        text_key = f'Dataset_customer{customer_id}/manual_input_{customer_id}.txt'

        s3.put_object(
            Bucket=bucket_name,
            Key=text_key,
            Body=user_text.encode('utf-8')
        )

        _update_dataset(customer_id, f'Dataset_customer{customer_id}/')

        return JSONResponse(content={
            "message": f"Text added successfully to dataset for customer {customer_id}",
            "text_file": f"manual_input_{customer_id}.txt"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add_faq")
def add_faq(customer_id: str = Body(...), question: str = Body(...), answer: str = Body(...)):
    try:
        s3 = boto3.client('s3')
        bucket_name = os.environ['AWS_S3_BUCKET_NAME']
        faq_key = f'Dataset_customer{customer_id}/faq_{customer_id}.json'

        try:
            obj = s3.get_object(Bucket=bucket_name, Key=faq_key)
            faq_data = json.loads(obj['Body'].read().decode('utf-8'))
        except s3.exceptions.NoSuchKey:
            faq_data = {}

        faq_data[question] = answer

        s3.put_object(
            Bucket=bucket_name,
            Key=faq_key,
            Body=json.dumps(faq_data).encode('utf-8')
        )

        _update_dataset(customer_id, f'Dataset_customer{customer_id}/')

        return JSONResponse(content={
            "message": f"FAQ added successfully for customer {customer_id}",
            "faq_file": f"faq_{customer_id}.json"
        }, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/ivm/generate_email")
async def agentic_reply(data: dict = Body(...)):
    try:
        custom_prompt = """
        The subject of the email is "Quotation Message", do not mention the keyword, subject
        The email should be formal and professional
        The receiver should be addressed as "Dear Sir/Madam"
        You are provided some context, using that context, mention the details about the quotation
        such as the order Id, Reference ID quantity, and the product name, this information should only be provided from the context, do not make up any information.
        The body should contain "We are pleased to provide you with this quotation for your consideration", you can rephrase this line but keep the meaning same.
        Dont mention anything about the senders details, such as Name, Signature or Email anything, just provide the email body.
        We are the ones sending quotation to the receiver. generate the email based on the context provided,
        Do not mention about the remark, Item Price, Expense Type and category keep it hidden in the Email, do not mention it.
        Do not leave any Brackets, to be filled later on in the email, this is goging to be automated with no human intervention so provide the response accordingly.
        Mandatorily end the email with "Here's the Attested Link for the same: "
        Do not add "```" at the end of the message

"""
        reply = get_agentic_reply(custom_prompt, data)
        return JSONResponse(content={"reply": reply}, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post(("/crm/suggest_email"))
async def suggest_email(data: dict = Body(...)):
    try:
        custom_prompt = """
        with this data, as a customer relation management email chatbot, suggest what kind of email you can send to this person, depending on this data, suggest a professional email to be sent to this person.
        Please think carefully and return a single JSON object with:
        - **subject**: The subject line for the professional email.
        - **message**: The body of the email.
            
        """
        reply = get_agentic_reply(custom_prompt, data)
        return JSONResponse(content=reply, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/crm/suggest_followup")
async def suggest_followup(data: dict = Body(...)):
    try:
        custom_prompt = """
        As a customer service specialist, analyze this enquiry data and provide strategic follow-up suggestions.
        Consider:
        - Customer's current status and interest level
        - Source of reference
        - Time since last contact
        - Any specific requirements or queries mentioned
        
        Return a JSON object with  talking points, and preparation notes, only return concise keypoints, talk only on gunpoints.
        """

        data["request_type"] = "follow_up_suggestion"
        reply = get_agentic_reply(custom_prompt, data)
        return JSONResponse(content=reply, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)