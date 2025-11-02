import os
import pypdf
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file. Please check your setup.")

# Initialize the Gemini Client
try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    print(f"Error initializing Gemini client: {e}")
    print("Ensure you have a valid API key.")
    exit()

def extract_text_from_file(filepath):
    """
    Extracts text from a .txt file or a .pdf file using pypdf.
    """
    file_extension = os.path.splitext(filepath)[1].lower()
    text = ""
    
    if file_extension == '.pdf':
        try:
            reader = pypdf.PdfReader(filepath)
            for page in reader.pages:
                text += page.extract_text() + "\n"
            print(f"Successfully extracted text from PDF: {filepath}")
            return text
        except Exception as e:
            print(f"Error processing PDF file {filepath}: {e}")
            return None
            
    elif file_extension == '.txt':
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Error: Text file not found at {filepath}")
            return None
            
    else:
        print(f"Error: Unsupported file type: {file_extension}")
        return None
    

def analyze_resume(resume_text, job_description_text):
    """
    Sends the resume and JD to the Gemini model for structured analysis.
    """
    # The multi-part prompt template is the "Magic"
    prompt_template = f"""
    You are an expert ATS (Applicant Tracking System) and Career Coach. Your task is to analyze a RESUME against a JOB DESCRIPTION.

    1. **RESUME:**
    ---
    {resume_text}
    ---

    2. **JOB DESCRIPTION:**
    ---
    {job_description_text}
    ---

    Your output MUST be a single, valid JSON object following the required schema.

    REQUIRED OUTPUT SCHEMA:
    {{
      "Match_Score": int,
      "Missing_Keywords": list,
      "Suggested_Rewrites": list
    }}
    """
    
    # Configure the model to ensure JSON output
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "Match_Score": {"type": "integer"},
                "Missing_Keywords": {"type": "array", "items": {"type": "string"}},
                "Suggested_Rewrites": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["Match_Score", "Missing_Keywords", "Suggested_Rewrites"]
        }
    )

    # Call the model
    print("\n--- Sending to Gemini Pro for Analysis... ---\n")
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt_template,
        config=config
    )
    
    return response.text

def display_report(json_output):
    """
    Formats the raw JSON output into a clean, readable report.
    """
    try:
        report = json.loads(json_output)
    except json.JSONDecodeError:
        print("\n--- ERROR: Could not decode JSON output from AI. ---")
        print(json_output)
        return

    print("="*60)
    print("AI RESUME OPTIMIZER: GAP ANALYSIS REPORT")
    print("="*60)
    
    print(f"**MATCH SCORE:** {report.get('Match_Score', 'N/A')}/100")
    print("\n--- MISSING CRITICAL KEYWORDS ---")
    if report.get('Missing_Keywords'):
        for keyword in report['Missing_Keywords']:
            print(f"- {keyword}")
    else:
        print("- All major keywords present. Great job!")

    print("\n--- ACTIONABLE REWRITES (HIGH UTILITY) ---")
    if report.get('Suggested_Rewrites'):
        for i, rewrite in enumerate(report['Suggested_Rewrites']):
            print(f"[{i+1}] {rewrite}")
    
    print("\n" + "="*60 + "\n")


if __name__ == '__main__':
    print("--- 1. Running Initial Demo (Generic Resume) ---")
    
    generic_resume = extract_text_from_file('revised_resume.pdf')
   
    job_description = extract_text_from_file('job_description.txt')

    if generic_resume and job_description:
        raw_output_generic = analyze_resume(generic_resume, job_description)
        display_report(raw_output_generic)
