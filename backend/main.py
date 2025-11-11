from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import google.generativeai as genai
from schemas.llm_models import TextGenerationRequest, TextGenerationResponse
import logging
from crewai import Crew, Task
from agents.user_profiler import UserProfilerAgents
from agents.resume_optimizer import ResumeOptimizerAgents
from tools.rag_tool import RAGTool # Import RAG tool for direct use if needed

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# --- FastAPI App Setup ---
app = FastAPI(
    title="Career Co-pilot Backend",
    description="API for AI-powered career assistance using Gemini, RAG, and Crew AI."
)

# Configure CORS
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000" # For local development
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Gemini API Configuration ---
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    logger.critical("GEMINI_API_KEY not found in environment variables. Please set it.")
    raise ValueError("GEMINI_API_KEY not found in environment variables.")

genai.configure(api_key=gemini_api_key)

# --- Function to determine the best Gemini model (as you have it) ---
def get_gemini_model_name():
    """
    Lists available Gemini models and returns the best one for text generation,
    preferring newer models like gemini-2.5-flash or gemini-2.0-flash-exp.
    """
    logger.info("--- Listing available Gemini models with 'generateContent' support ---")
    available_models_for_text = []
    try:
        for m in genai.list_models():
            if "generateContent" in m.supported_generation_methods:
                available_models_for_text.append(m.name)
                logger.info(f"  - {m.name} (Supported methods: {m.supported_generation_methods})")
    except Exception as e:
        logger.error(f"  Error listing models: {e}")
        raise RuntimeError(f"Could not list available Gemini models: {e}. Check API key and network.")
    logger.info("------------------------------------------------------------------")

    if not available_models_for_text:
        raise RuntimeError("No Gemini models found that support 'generateContent' with this API key.")

    preferred_models = [
        'models/gemini-2.5-flash', 'gemini-2.5-flash',
        'models/gemini-2.0-flash-exp', 'gemini-2.0-flash-exp',
        'models/gemini-2.0-flash', 'gemini-2.0-flash',
        'models/gemini-1.5-flash', 'gemini-1.5-flash',
        'models/gemini-flash-latest', 'gemini-flash-latest',
        'models/gemini-pro-latest', 'gemini-pro-latest'
    ]
    
    for preferred in preferred_models:
        if preferred in available_models_for_text:
            logger.info(f"Using '{preferred}' as the preferred model.")
            return preferred
    
    fallback_model = available_models_for_text[0]
    logger.warning(f"WARNING: No preferred models available. Falling back to '{fallback_model}'.")
    return fallback_model

# --- Initialize the Gemini Model for direct text generation (globally during startup) ---
try:
    chosen_model_name = get_gemini_model_name()
    gemini_model = genai.GenerativeModel(chosen_model_name)
    logger.info(f"Successfully initialized Gemini model for text generation: {chosen_model_name}")
except Exception as e:
    logger.critical(f"Fatal error during Gemini text generation model initialization: {e}")
    raise RuntimeError(f"Application failed to start due to Gemini model initialization: {e}")

# --- Initialize Agents globally ---
user_profiler_agents = UserProfilerAgents()
resume_optimizer_agents = ResumeOptimizerAgents()
rag_tool_instance = RAGTool() # Can be used directly if an endpoint needs it

# --- API Endpoints ---

@app.get("/")
async def read_root():
    return {"message": "Welcome to the Career Co-pilot Backend! Visit /docs for API documentation."}

@app.post("/generate-text", response_model=TextGenerationResponse)
async def generate_text_endpoint(request: TextGenerationRequest):
    """
    Generates text using the Gemini model for simple prompts (e.g., quick questions).
    """
    # (Your existing generate_text_endpoint logic remains here)
    try:
        response = gemini_model.generate_content(
            request.prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=request.max_tokens,
                temperature=request.temperature,
            ),
        )
        
        logger.info(f"Response object: {response}")
        if hasattr(response, 'prompt_feedback') and response.prompt_feedback.block_reason:
            block_reason = response.prompt_feedback.block_reason
            logger.warning(f"Content blocked. Reason: {block_reason}")
            raise HTTPException(
                status_code=400, 
                detail=f"Content generation blocked by safety filters. Reason: {block_reason}"
            )
        
        if response.candidates and len(response.candidates) > 0:
            candidate = response.candidates[0]
            finish_reason = candidate.finish_reason if hasattr(candidate, 'finish_reason') else None
            
            if finish_reason and finish_reason not in [1, 2, 'STOP', 'MAX_TOKENS']:
                logger.warning(f"Generation blocked or failed. Finish reason: {finish_reason}")
                raise HTTPException(
                    status_code=400,
                    detail=f"Content generation blocked or incomplete. Finish reason: {finish_reason}"
                )
            
            if candidate.content and candidate.content.parts:
                generated_text = candidate.content.parts[0].text
                if finish_reason in [2, 'MAX_TOKENS']:
                    logger.info(f"Response truncated at max_tokens limit.")
                
                return TextGenerationResponse(
                    generated_text=generated_text,
                    model_name=chosen_model_name
                )
        
        logger.error(f"Unexpected response structure for prompt: '{request.prompt[:50]}...' Response: {response}")
        raise HTTPException(
            status_code=500,
            detail="Received unexpected response structure from Gemini API. Check server logs."
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating text for prompt: '{request.prompt[:50]}...' - {type(e).__name__}: {e}")
        if "quota" in str(e).lower() or "resource exhausted" in str(e).lower():
            raise HTTPException(
                status_code=429,
                detail=f"API quota exceeded. Please try again later. Error: {e}"
            )
        raise HTTPException(status_code=500, detail=f"Failed to generate text: {e}")

@app.post("/process-user-profile")
async def process_user_profile(user_input: str = Form(...), resume_file: UploadFile = File(None)):
    """
    Processes user input and optionally an uploaded resume to build a user profile using Crew AI.
    """
    temp_file_path = None
    try:
        initial_context = f"Initial user input: {user_input}\n"

        if resume_file:
            # Save the uploaded resume to a temporary location for the tool to access
            upload_dir = "./uploads"
            os.makedirs(upload_dir, exist_ok=True)
            temp_file_path = os.path.join(upload_dir, resume_file.filename)
            with open(temp_file_path, "wb") as buffer:
                buffer.write(await resume_file.read())
            
            initial_context += f"User has also provided a resume file at: {temp_file_path}\n"
            logger.info(f"Resume uploaded and saved to {temp_file_path}")

        # Define tasks
        profile_gathering_task = Task(
            description=f"""
                Analyze the following user information and any provided resume to create a detailed professional profile.
                If a resume file path is provided, use the File Parser Tool to extract its content.
                Focus on extracting skills, experience, education, and career goals.
                Context: {initial_context}
                After gathering information, output the user's profile in a structured JSON format.
            """,
            expected_output="A JSON object containing the user's full professional profile (e.g., {'name': 'John Doe', 'skills': ['Python', 'AWS'], ...}).",
            agent=user_profiler_agents.user_profiler_agent(),
            tools=[user_profiler_agents.file_parser_tool], # Ensure agent has access to its tool
            async_execution=False
        )

        # Create a crew
        crew = Crew(
            agents=[user_profiler_agents.user_profiler_agent()],
            tasks=[profile_gathering_task],
            verbose=True # Show verbose output for agents' thinking process
        )

        logger.info("Starting user profiling crew...")
        result = crew.kickoff()
        logger.info("User profiling crew finished.")

        return {"status": "success", "profile": result}
    except Exception as e:
        logger.error(f"Error processing user profile: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process user profile: {e}")
    finally:
        # Clean up temporary file if it was created
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            logger.info(f"Cleaned up temporary file: {temp_file_path}")


# @app.post("/optimize-resume")
# async def optimize_resume(
#     resume_content: str = Form(None), # Can be direct text or a reference to an uploaded resume
#     job_description: str = Form(...),
#     resume_file: UploadFile = File(None)
# ):
#     """
#     Optimizes a user's resume against a job description using Crew AI.
#     """
#     temp_resume_path = None
#     try:
#         full_resume_content = resume_content # Start with direct text content

#         if resume_file:
#             # Save the uploaded resume to a temporary location for the tool to access
#             upload_dir = "./uploads"
#             os.makedirs(upload_dir, exist_ok=True)
#             temp_resume_path = os.path.join(upload_dir, resume_file.filename)
#             with open(temp_resume_path, "wb") as buffer:
#                 buffer.write(await resume_file.read())
            
#             # Use the file parser tool to get the actual text content from the uploaded file
#             # This ensures consistency whether it's direct text or a file
#             parsed_resume_text = resume_optimizer_agents.file_parser_tool._run(temp_resume_path)
#             if "Error:" in parsed_resume_text:
#                 raise ValueError(parsed_resume_text)
#             full_resume_content = parsed_resume_text
#             logger.info(f"Resume file '{resume_file.filename}' parsed successfully.")
        
#         if not full_resume_content:
#             raise HTTPException(status_code=400, detail="Either 'resume_content' or 'resume_file' must be provided.")

#         # Define tasks for the resume optimizer agent
#         optimize_task = Task(
#             description=f"""
#                 Review the following user resume and target job description.
#                 Identify key skills and requirements from the job description.
#                 Suggest specific, actionable improvements to the resume to better match the job description.
#                 Use the RAG Information Retrieval Tool to get resume best practices and action verb suggestions.

#                 User Resume:
#                 {full_resume_content}

#                 Target Job Description:
#                 {job_description}

#                 Provide detailed recommendations, including rewritten bullet points and missing keywords.
#             """,
#             expected_output="A detailed list of resume optimization suggestions, with examples.",
#             agent=resume_optimizer_agents.resume_optimizer_agent(),
#             tools=[resume_optimizer_agents.rag_tool, resume_optimizer_agents.file_parser_tool],
#             async_execution=False
#         )

#         crew = Crew(
#             agents=[resume_optimizer_agents.resume_optimizer_agent()],
#             tasks=[optimize_task],
#             verbose=True
#         )

#         logger.info("Starting resume optimization crew...")
#         result = crew.kickoff()
#         logger.info("Resume optimization crew finished.")

#         return {"status": "success", "optimization_suggestions": result}
#     except Exception as e:
#         logger.error(f"Error optimizing resume: {e}", exc_info=True)
#         raise HTTPException(status_code=500, detail=f"Failed to optimize resume: {e}")
#     finally:
#         if temp_resume_path and os.path.exists(temp_resume_path):
#             os.remove(temp_resume_path)
#             logger.info(f"Cleaned up temporary resume file: {temp_resume_path}")