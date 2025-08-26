import os
import io
import fitz  
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from dotenv import load_dotenv
import torch


load_dotenv()


genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SentenceTransformer("all-MiniLM-L6-v2")


st.set_page_config(page_title="AI Resume Matcher Pro", layout="centered")
st.markdown("<h1>🤖 HireMatch Pro</h1>", unsafe_allow_html=True)
st.markdown("<h3>AI Resume Matcher</h3>", unsafe_allow_html=True)


uploaded_file = st.file_uploader("📄 Upload your Resume (PDF)", type="pdf")
job_description = st.text_area("📝 Paste the Job Description below")



def extract_text_from_pdf(file):
    text = ""
    with fitz.open(stream=file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()


def compute_similarity(resume_text, job_desc):
    embeddings = model.encode([resume_text, job_desc], device=device)
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])
    return round(similarity[0][0] * 100.00)

def input_pdf_setup(file_io):
    text = extract_text_from_pdf(file_io)
    return [text]



def get_gemini_response(prompt, pdf_content, job_description):
    full_input = f"{prompt}\n\nResume:\n{pdf_content[0]}\n\nJob Description:\n{job_description}"
    model = genai.GenerativeModel('models/gemini-2.0-flash')
    response = model.generate_content(full_input)
    return response.text


evaluation_prompt = """
You are an experienced Technical Human Resource Manager with a strong background in technical recruitment and candidate evaluation.

Please review the following resume in comparison with the provided job description. Your goal is to provide a respectful, constructive, and motivating evaluation as of May 2025.

Kindly include:
1. **Strengths** – What does the candidate do well? Highlight any experiences, skills, or achievements that stand out in relation to the job description.
2. **Areas for Improvement** – Gently mention any gaps or qualifications that could be enhanced, keeping the tone supportive and respectful.
3. **Overall Fit & Relevance** – How well does the candidate align with the role? Comment on the suitability and potential for success in this position.
4. **Encouragement** – Offer a few kind, motivating words to inspire the candidate, regardless of the match level.

Maintain a professional, empathetic, and human tone—your feedback should reflect both your expertise and your understanding of the candidate's journey.
"""


ats_prompt = """
You are an intelligent and modern Applicant Tracking System (ATS) with expertise in data science, recruitment analytics, and natural language processing.

As of May 2025, please evaluate the candidate’s resume against the job description provided. Offer a clear, structured, and respectful assessment covering the following:

1. **Percentage Match** – Based on keyword relevance, skills alignment, and role compatibility.
2. **Missing or Weak Keywords** – List important terms or phrases from the job description that are absent or underrepresented in the resume.
3. **Final Thoughts** – Share a brief and encouraging summary of the candidate’s alignment with the role, along with any suggestions for improving ATS compatibility in future applications.

Ensure your tone remains constructive and supportive, as this feedback may be shared with the candidate to help them grow in their job search journey.
"""



def handle_button_click(button_type):
    if uploaded_file and job_description.strip():
        try:
            file_bytes = uploaded_file.read()
            file_for_extraction = io.BytesIO(file_bytes)
            resume_text = extract_text_from_pdf(file_for_extraction)
            if button_type == "similarity":
                score = compute_similarity(resume_text, job_description)
                st.success(f"✅ Resume & Job Match Score: {score}%")
            elif button_type == "evaluation":
                content = input_pdf_setup(io.BytesIO(file_bytes))
                result = get_gemini_response(evaluation_prompt, content, job_description)
                st.subheader("📋 Gemini Evaluation")
                st.write(result)
            elif button_type == "ats_analysis":
                content = input_pdf_setup(io.BytesIO(file_bytes))
                result = get_gemini_response(ats_prompt, content, job_description)
                st.subheader("📈 ATS Match Analysis")
                st.write(result)
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
    else:
        st.warning("⚠️ Please upload a resume and provide a job description.")


if st.button("🎯 Calculate Similarity Score "):
    handle_button_click("similarity")


if st.button("🧠 Evaluate Resume "):
    handle_button_click("evaluation")


if st.button("📊 ATS Score & Analysis "):
    handle_button_click("ats_analysis")

