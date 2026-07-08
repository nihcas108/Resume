import streamlit as st 
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re 
from collections import Counter
import nltk 
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag 
#connection of css
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Load custom external CSS file
load_css("Style.css")

# Download necessary NLTK resources once
@st.cache_resource
def download_nltk_data():
    nltk.download("punkt")
    nltk.download("punkt_tab")
    nltk.download("stopwords")
    nltk.download("averaged_perceptron_tagger")

download_nltk_data()

# Page configuration
st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide") 

# Sidebar setup
with st.sidebar:
    st.title("About")
    st.write("Upload your resume in PDF format to analyze its content and compare it against job descriptions.")
    st.header("Instructions")
    st.write("1. Upload your resume (PDF).")  
    st.write("2. Paste the Target Job Description.")
    st.write("3. Click 'Analyze Resume' to see results.")

st.markdown("<h1 style='text-align: center;'>📄 Resume & Job Description Analyzer</h1>", unsafe_allow_html=True)
st.write("---")

# ==========================================
# 🛠️ HELPER FUNCTIONS
# ==========================================

def extract_text_from_pdf(uploaded_file):
    """Extracts raw text from an uploaded PDF file."""
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    extracted_text = ""
    for page in pdf_reader.pages:
        text = page.extract_text()
        if text:
            extracted_text += text + " "
    return extracted_text

def clean_text(text):
    """Cleans text by converting to lowercase and removing special characters."""
    text = text.lower()
    text = re.sub(r'http\S+\s*', ' ', text)  # Remove URLs
    text = re.sub(r'[^\w\s]', '', text)     # Remove punctuation
    text = re.sub(r'\s+', ' ', text)        # Remove extra whitespace
    return text.strip()

def calculate_similarity(resume_text, job_desc_text):
    """Calculates TF-IDF Cosine Similarity match percentage."""
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_desc_text])
    similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(similarity_score * 100, 2)

def extract_missing_keywords(resume_text, job_desc_text):
    """Finds top keywords present in the Job Description but missing from the Resume."""
    stop_words = set(stopwords.words('english'))
    
    # Tokenize and filter stop words
    jd_words = [word for word in word_tokenize(clean_text(job_desc_text)) if word not in stop_words and len(word) > 2]
    resume_words = set([word for word in word_tokenize(clean_text(resume_text)) if word not in stop_words])
    
    # Count frequency of keywords in JD
    jd_word_counts = Counter(jd_words)
    
    # Identify missing keywords
    missing_keywords = [word for word, count in jd_word_counts.most_common(20) if word not in resume_words]
    return missing_keywords[:10]

# ==========================================
# 📥 USER INPUT SECTION
# ==========================================

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Upload Resume")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

with col2:
    st.subheader("2. Job Description")
    job_description = st.text_area("Paste the job description here...", height=200)

# ==========================================
# 📊 ANALYSIS & RESULTS
# ==========================================

if st.button("🚀 Analyze Resume", use_container_width=True):
    if uploaded_file is not None and job_description.strip() != "":
        with st.spinner("Analyzing resume against job description..."):
            # Extract and Clean Text
            raw_resume_text = extract_text_from_pdf(uploaded_file)
            cleaned_resume = clean_text(raw_resume_text)
            cleaned_jd = clean_text(job_description)
            
            if not raw_resume_text.strip():
                st.error("Could not extract text from the PDF. Please ensure it's not a scanned image PDF.")
            else:
                # 1. Similarity Score
                match_score = calculate_similarity(cleaned_resume, cleaned_jd)
                
                st.success("Analysis Complete!")
                st.write("---")
                
                # Top Metrics Row
                m1, m2, m3 = st.columns(3)
                m1.metric("Match Score", f"{match_score}%")
                m2.metric("Word Count", len(raw_resume_text.split()))
                m3.metric("Est. Read Time", f"{max(1, len(raw_resume_text.split()) // 200)} min")
                
                # Score Progress Bar
                st.progress(match_score / 100)
                
                # 2. Missing Keywords & Recommendations
                st.subheader("🔑 Missing Key Terms")
                missing_words = extract_missing_keywords(raw_resume_text, job_description)
                
                if missing_words:
                    st.warning("Consider adding these important keywords from the job description to improve ATS ranking:")
                    st.write(", ".join([f"`{word}`" for word in missing_words]))
                else:
                    st.info("Great job! Your resume covers the top key terms in the job description.")
                    
                # 3. Frequency Analysis Chart
                st.subheader("📈 Top Keywords Frequency in Resume")
                stop_words = set(stopwords.words('english'))
                resume_words = [w for w in word_tokenize(cleaned_resume) if w not in stop_words and len(w) > 2]
                top_words = Counter(resume_words).most_common(10)
                
                if top_words:
                    words, counts = zip(*top_words)
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.barh(words[::-1], counts[::-1], color='#4CAF50')
                    ax.set_xlabel('Count')
                    ax.set_title('Most Frequent Words in Resume')
                    st.pyplot(fig)
                    
    else:
        st.error("Please upload a PDF resume AND paste a job description before analyzing.")