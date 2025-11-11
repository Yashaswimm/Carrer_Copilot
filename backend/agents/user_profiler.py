from crewai import Agent
from crewai.llm import LLM
from langchain_google_genai import ChatGoogleGenerativeAI
from tools.file_parser import FileParserTool
from config.prompts import USER_PROFILER_PROMPT
import os
import logging

logger = logging.getLogger(__name__)

class UserProfilerAgents:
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
        
        self.file_parser_tool = FileParserTool()
        
    def user_profiler_agent(self):
        return Agent(
            role='User Profiler',
            goal='Gather comprehensive information about the user\'s career background, skills, and aspirations.',
            backstory="""You are an expert career consultant, skilled at extracting key details from individuals to build
                         a complete and accurate professional profile. You are empathetic and thorough.""",
            llm=self.llm,
            tools=[self.file_parser_tool],
            verbose=True,
            allow_delegation=False,
            max_iter=5
        )