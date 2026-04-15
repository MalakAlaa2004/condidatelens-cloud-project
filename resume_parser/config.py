"""Configuration and prompt templates for resume parsing."""

MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
ADAPTER_PATH = "./resume_parser_lora_adapter"

ENTITY_KEYS = [
    "Name",
    "Email Address",
    "Location",
    "Companies worked at",
    "Designation",
    "Degree",
    "College Name",
    "Graduation Year",
    "Skills",
    "Years of Experience",
]

SINGLE_VALUE_FIELDS = {
    "Name",
    "Email Address",
    "Location",
    "Years of Experience",
}

LIST_FIELDS = {
    "Companies worked at",
    "Designation",
    "Degree",
    "College Name",
    "Graduation Year",
    "Skills",
}

SYSTEM_PROMPT = (
    "You are an expert resume parser. Extract structured information "
    "from the given resume text and return it as a JSON object."
)

USER_TEMPLATE = (
    'Extract the following entities from this resume and return them as a '
    'JSON object with these keys: "Name", "Email Address", "Location", '
    '"Companies worked at", "Designation", "Degree", "College Name", '
    '"Graduation Year", "Skills", "Years of Experience".\n\n'
    'For fields with multiple values, use a list. '
    'For fields not found in the resume, use null.\n\n'
    'Resume:\n---\n{resume}\n---'
)

SAMPLE_RESUME = """
John Smith
Software Engineer - Google

San Francisco, CA - john.smith@gmail.com

WORK EXPERIENCE

Senior Software Engineer
Google - Mountain View, CA
June 2019 to Present

Software Engineer
Amazon - Seattle, WA
January 2016 to May 2019

EDUCATION

Master of Science in Computer Science
Stanford University
2015

Bachelor of Science in Computer Engineering
UC Berkeley
2013

SKILLS

Python, Java, C++, Go, Kubernetes, Docker, TensorFlow, AWS, GCP, SQL, Git, REST APIs, Microservices, Machine Learning

ADDITIONAL INFORMATION

8 years of experience in software engineering
""".strip()
