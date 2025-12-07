import streamlit as st
import PyPDF2
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="AI Resume Critiquer", page_icon="page", layout="centered")

st.title("AI Resume Critiquer")
st.markdown("Upload your resume and get AI-powered feedback!")

# Load model
model = ChatOllama(model="gemma3:4b")

uploaded_file = st.file_uploader("Choose a PDF or TXT file", type=["pdf", "txt"])
job_role = st.text_input("Enter the job role you are applying for (optional):")

def extract_text(file):
    if file.type == "application/pdf":
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text

    elif file.type == "text/plain":
        return file.read().decode("utf-8")

    else:
        st.error("Unsupported file type.")
        return None


if st.button("Analyze Resume"):
    if uploaded_file is None:
        st.warning("Please upload a resume file to proceed.")
        st.stop()

    try:
        file_content = extract_text(uploaded_file)

        if not file_content or not file_content.strip():
            st.error("The uploaded file appears empty. Please upload a valid resume.")
            st.stop()

        prompt = f"""
        Please analyze this resume and provide constructive feedback.

        Focus on the following:
        1. Content clarity and impact
        2. Skills presentation
        3. Experience descriptions
        4. Suggestions for improving it for role: {job_role if job_role else "General Applications"}

        Resume:
        {file_content}
        """

        # AI Response
        response = model.invoke([
            HumanMessage(
                content=
                "You are an expert in resume reviewing. Provide clear, structured feedback.\n\n" + prompt
            )
        ])

        st.markdown("### AI Resume Analysis & Feedback")
        st.write(response.content)

    except Exception as e:
        st.error(f"An error occurred: {e}")
