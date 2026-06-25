"""
PDF Parser utility for PaperTrail AI.

Provides utility functions to parse and extract text and metadata from PDF files using
pypdf (a pure-Python library to avoid native compilation on ARM64), preparing them for agent consumption.
"""

import pypdf

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Reads a PDF file and extracts text from all of its pages.
    
    Args:
        pdf_path (str): The absolute or relative path to the PDF file.
        
    Returns:
        str: The full extracted text as a single string, or an empty string if extraction fails.
    """
    try:
        # Open the PDF file in read-binary mode
        with open(pdf_path, 'rb') as file:
            # Initialize the PDF reader
            reader = pypdf.PdfReader(file)
            
            # List to store the text from each individual page
            extracted_pages = []
            
            # Loop through every page in the PDF document
            for page in reader.pages:
                # Extract text from the current page
                page_text = page.extract_text()
                if page_text:
                    extracted_pages.append(page_text)
            
            # Combine all pages' text into a single string separated by newlines
            return "\n".join(extracted_pages)
            
    except Exception as e:
        # Log the error details and return an empty string
        print(f"Error extracting text from PDF '{pdf_path}': {e}")
        return ""


