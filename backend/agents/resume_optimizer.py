from crewai import Agent
from crewai.llm import LLM
from langchain_google_genai import ChatGoogleGenerativeAI
from tools.rag_tool import RAGTool
from tools.file_parser import FileParserTool
from config.prompts import RESUME_OPTIMIZER_PROMPT
import os
import logging

logger = logging.getLogger(__name__)

class ResumeOptimizerAgents:
    def __init__(self):
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables.")
        
        # Use CrewAI's native LLM wrapper with proper provider prefix
        self.llm = LLM(
            model="gemini/gemini-2.5-flash",  # Use "gemini/" prefix for LiteLLM
            api_key=gemini_api_key,
            temperature=0.7
        )
        
        self.rag_tool = RAGTool()
        self.file_parser_tool = FileParserTool()

    def resume_optimizer_agent(self):
        return Agent(
            role='Resume Optimizer',
            goal='Optimize a user\'s resume for a specific job description or general best practices.',
            backstory="""You are an experienced recruitment specialist with an eye for detail.
                         You know exactly what recruiters look for in a resume and how to tailor
                         it to maximize impact and keyword matching.""",
            llm=self.llm,
            tools=[self.rag_tool, self.file_parser_tool],
            verbose=True,
            allow_delegation=False
        )