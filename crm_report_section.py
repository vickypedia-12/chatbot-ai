import dotenv
import os
import google.generativeai as genai


dotenv.load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-1.5-flash")

data = [
    {
        "select": "N/A",
        "query_id": 14,
        "date": "27-Nov-24",
        "name": "Jon Stewart Doe",
        "phone": "6019521325",
        "email": "rahul@mail.com",
        "offerings": "Ground Handling",
        "location": "New York",
        "status": "New",
        "query": "Inquiry about services",
        "reference": "Referral",
        "type": "Duplicate",
        "numberofduplicates": 12,
        "actions": "Follow-up Required"
    },
    {
        "select": "N/A",
        "query_id": 13,
        "date": "27-Nov-24",
        "name": "Gottfried Wilhelm Leibniz",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "Los Angeles",
        "status": "New",
        "query": "Request for pricing",
        "reference": "Business Event",
        "type": "Duplicate",
        "numberofduplicates": 11,
        "actions": "Send Quote"
    },
    {
        "select": "N/A",
        "query_id": 12,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "Chicago",
        "status": "New",
        "query": "Interested in partnership",
        "reference": "Online Search",
        "type": "Duplicate",
        "numberofduplicates": 10,
        "actions": "Schedule Meeting"
    },
    {
        "select": "N/A",
        "query_id": 11,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "rahul@mail.co",
        "offerings": "Ground Handling",
        "location": "Houston",
        "status": "New",
        "query": "Follow-up on previous inquiry",
        "reference": "Conference",
        "type": "Duplicate",
        "numberofduplicates": 9,
        "actions": "Provide Additional Info"
    },
    {
        "select": "N/A",
        "query_id": 10,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Cabin Crew",
        "location": "Miami",
        "status": "New",
        "query": "Job application submission",
        "reference": "Website",
        "type": "Duplicate",
        "numberofduplicates": 8,
        "actions": "Review Application"
    },
    {
        "select": "N/A",
        "query_id": 9,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "Seattle",
        "status": "New",
        "query": "Service customization request",
        "reference": "Referral",
        "type": "Duplicate",
        "numberofduplicates": 7,
        "actions": "Customize Proposal"
    },
    {
        "select": "N/A",
        "query_id": 8,
        "date": "27-Nov-24",
        "name": "Gottfried Wilhelm Leibniz",
        "phone": "6019521325",
        "email": "damodar@3.com",
        "offerings": "Cabin Crew",
        "location": "Dallas",
        "status": "New",
        "query": "Interview scheduling",
        "reference": "Recruitment Fair",
        "type": "Duplicate",
        "numberofduplicates": 6,
        "actions": "Confirm Interview"
    },
    {
        "select": "N/A",
        "query_id": 7,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "San Francisco",
        "status": "New",
        "query": "Bulk service inquiry",
        "reference": "Online Ad",
        "type": "Duplicate",
        "numberofduplicates": 5,
        "actions": "Prepare Bulk Quote"
    },
    {
        "select": "N/A",
        "query_id": 6,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Cabin Crew",
        "location": "Denver",
        "status": "New",
        "query": "Training program details",
        "reference": "Email Campaign",
        "type": "Duplicate",
        "numberofduplicates": 4,
        "actions": "Send Training Brochure"
    },
    {
        "select": "N/A",
        "query_id": 5,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "Boston",
        "status": "New",
        "query": "Service contract negotiation",
        "reference": "Direct Contact",
        "type": "Duplicate",
        "numberofduplicates": 3,
        "actions": "Negotiate Terms"
    },
    {
        "select": "N/A",
        "query_id": 4,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "Atlanta",
        "status": "New",
        "query": "Service feedback",
        "reference": "Customer Survey",
        "type": "Duplicate",
        "numberofduplicates": 2,
        "actions": "Analyze Feedback"
    },
    {
        "select": "N/A",
        "query_id": 3,
        "date": "27-Nov-24",
        "name": "Akash",
        "phone": "6019521325",
        "email": "akashyadv7233@gmail.com",
        "offerings": "Ground Handling",
        "location": "Philadelphia",
        "status": "New",
        "query": "Initial service request",
        "reference": "Website",
        "type": "Original",
        "numberofduplicates": 1,
        "actions": "Initiate Service Setup"
    },
    {
        "select": "N/A",
        "query_id": 2,
        "date": "27-Nov-24",
        "name": "Arvind Gupta",
        "phone": "9833911446",
        "email": "guptaarvind2602@gmail.com",
        "offerings": "Cabin Crew",
        "location": "Mumbai",
        "status": "New",
        "query": "Test",
        "reference": "Walk-in (Education-Fair)",
        "type": "Duplicate",
        "numberofduplicates": 2,
        "actions": "Verify Duplicate"
    },
    {
        "select": "N/A",
        "query_id": 1,
        "date": "27-Nov-24",
        "name": "Arvind Gupta",
        "phone": "9833911446",
        "email": "guptaarvind2602@gmail.com",
        "offerings": "Cabin Crew",
        "location": "Mumbai",
        "status": "New",
        "query": "Test",
        "reference": "Walk-in (Education-Fair)",
        "type": "Original",
        "numberofduplicates": 1,
        "actions": "Process Application"
    },
]

def create_prompt(data):
    prompt = f"""
    You are an expert data analyst. Based on the dataset provided, generate a comprehensive, high-level report summarizing key insights, trends, and patterns. The report should be suitable for a professional audience and include visualizations where appropriate.

    Data:

    {data}

    "Conduct a precise, strategic data analysis of the customer query dataset. Deliver a professional HTML Code that can be directly embedded into a report. :
    Analysis Objectives:

    Extract actionable intelligence from raw data
    Reveal hidden patterns and strategic insights
    Transform complex data into clear, visual narratives

    Visually Appealing HTML Dashboard:
    Embedd interactive charts
    Seamless, professional aesthetic
    Zero manual data interpretation required"

    Do not mention anything about Actionable Recommendations, Limitations, or Future Scope in the report.
    Give an HTML code, for the report in the response, embed the code for chart.js in the report, no need to make the report interactive and responsive.
    include points such as
    - Summary of Key Findings, in points
    - Query Distribution 
    - Overall Query Analysis
    - Query Analysis by Offerings 
    - Query Analysis by references
    - Query Analysis by Actions
    - Conclusion
    some instrcutions
    - make the charts of very small size ones.
    - keep the charts with the flow of html only that is in readable size.
    - make sure the report is professional 
    - add bold colors in the report
    """
    return prompt

def generate_report(data):
    prompt = create_prompt(data)
    try:
        response = model.generate_content(prompt, stream=True)
        response_text = ""
        for chunk in response:
            response_text += chunk.text
        return response_text
    except Exception as e:
        return f"An error occurred: {e}"    
        


def main():
    report = generate_report(data)
    with open ("report.html", "w") as f:
        f.write(report)
    
    print ("Report generated successfully")


if __name__ == "__main__":
    main()
