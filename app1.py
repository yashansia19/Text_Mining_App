import nltk
from nltk.corpus import stopwords
from rake_nltk import Rake
from transformers import pipeline
import pdfplumber
import tkinter as tk
from tkinter import filedialog, scrolledtext
import threading

# Download NLTK resources (only once, cached afterwards)
nltk.download("stopwords")
nltk.download("punkt")

# ---------- Helper Functions ----------
def extract_text_from_pdf(pdf_path):
    """Extract all text from a PDF file using pdfplumber."""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def summarize_text(text):
    """Summarize long text in safe chunks."""
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

    max_chunk = 800  # keep chunks under 1024 tokens
    sentences = text.split(". ")
    current_chunk = ""
    chunks = []

    for sentence in sentences:
        if len(current_chunk.split()) + len(sentence.split()) <= max_chunk:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    if current_chunk:
        chunks.append(current_chunk.strip())

    summary = ""
    for chunk in chunks:
        part = summarizer(chunk, max_length=120, min_length=30, do_sample=False)[0]["summary_text"]
        summary += part + " "
    return summary.strip()

def process_pdf_task(pdf_path):
    """Heavy PDF processing task (runs in background thread)."""
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        result_area.insert(tk.END, "❌ The PDF seems empty or not text-based.\n")
        return

    result_area.insert(tk.END, "✅ PDF loaded successfully!\n\n")

    # ---------- Step 1: Keyword extraction ----------
    r = Rake(stopwords=stopwords.words("english"))
    r.extract_keywords_from_text(text)
    keywords = r.get_ranked_phrases()[:10]
    result_area.insert(tk.END, f"🔑 Keywords:\n{keywords}\n\n")

    # ---------- Step 2: Summarization ----------
    try:
        result_area.insert(tk.END, "⏳ Generating summary (this may take some time)...\n")
        summary = summarize_text(text)
        result_area.insert(tk.END, f"\n📝 Summary:\n{summary}\n\n")
    except Exception as e:
        result_area.insert(tk.END, f"⚠️ Summarization skipped (error: {e})\n\n")

    # ---------- Step 3: Flashcards ----------
    flashcards = [(f"What is {kw}?", f"{kw} is related to: {text[:100]}...") for kw in keywords]
    result_area.insert(tk.END, "📚 Flashcards:\n")
    for i, (q, a) in enumerate(flashcards, 1):
        result_area.insert(tk.END, f"\nQ{i}: {q}\nA{i}: {a}\n")

    # ---------- Step 4: MCQs ----------
    mcqs = []
    for kw in keywords[:5]:
        question = "Which of the following is mentioned in the text?"
        options = [kw, "Random Term 1", "Random Term 2", "Random Term 3"]
        mcqs.append((question, options, kw))

    result_area.insert(tk.END, "\n🎯 MCQs:\n")
    for i, (q, opts, ans) in enumerate(mcqs, 1):
        result_area.insert(tk.END, f"\nQ{i}: {q}\n")
        for j, opt in enumerate(opts, 1):
            result_area.insert(tk.END, f"   {j}. {opt}\n")
        result_area.insert(tk.END, f"✅ Answer: {ans}\n")

def process_pdf():
    """Run PDF selection and start background thread."""
    pdf_path = filedialog.askopenfilename(
        title="Select a PDF file", filetypes=[("PDF Files", "*.pdf")]
    )
    if not pdf_path:
        result_area.insert(tk.END, "❌ No file selected.\n")
        return

    # Clear old results
    result_area.delete("1.0", tk.END)
    result_area.insert(tk.END, "📂 Processing PDF...\n\n")

    # Run heavy processing in a background thread
    threading.Thread(target=process_pdf_task, args=(pdf_path,), daemon=True).start()

# ---------- GUI ----------
root = tk.Tk()
root.title("📘 Text Mining App (PDF to Flashcards & MCQs)")
root.geometry("800x600")

open_button = tk.Button(root, text="📂 Select PDF & Process", command=process_pdf, bg="lightblue")
open_button.pack(pady=10)

result_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=90, height=30)
result_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

root.mainloop()
