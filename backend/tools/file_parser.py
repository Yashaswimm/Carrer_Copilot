from crewai.tools import BaseTool
from docx import Document
import PyPDF2
import logging

logger = logging.getLogger(__name__)

class FileParserTool(BaseTool):
    name: str = "File Parser Tool"
    description: str = "A tool to parse text content from various file types like PDF and DOCX."

    def _run(self, file_path: str) -> str:
        """
        Parses the text content from a given file path.
        Supports .pdf and .docx files.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found at: {file_path}")

        file_extension = os.path.splitext(file_path)[1].lower()
        text_content = ""

        try:
            if file_extension == ".pdf":
                with open(file_path, "rb") as file:
                    reader = PyPDF2.PdfReader(file)
                    for page_num in range(len(reader.pages)):
                        text_content += reader.pages[page_num].extract_text() or ""
                logger.info(f"Parsed PDF file: {file_path}")
            elif file_extension == ".docx":
                doc = Document(file_path)
                for para in doc.paragraphs:
                    text_content += para.text + "\n"
                logger.info(f"Parsed DOCX file: {file_path}")
            elif file_extension == ".txt":
                with open(file_path, "r", encoding="utf-8") as file:
                    text_content = file.read()
                logger.info(f"Parsed TXT file: {file_path}")
            else:
                logger.warning(f"Unsupported file type for parsing: {file_path}")
                return f"Error: Unsupported file type '{file_extension}' for parsing."
        except Exception as e:
            logger.error(f"Error parsing file {file_path}: {e}")
            return f"Error parsing file: {e}"

        return text_content