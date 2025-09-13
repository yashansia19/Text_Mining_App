import nltk
from nltk.corpus import stopwords
from rake_nltk import Rake
from transformers import pipeline
import PyPDF2
import tkinter as tk
from tkinter import filedialog, scrolledtext

# Download NLTK resources (only once, cached afterwards)
nltk.download("stopwords")
nltk.download("punkt")

# ---------- Helper Functions ----------
def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

def process_pdf():
    pdf_path = filedialog.askopenfilename(
        title="Select a PDF file", filetypes=[("PDF Files", "*.pdf")]
    )
    if not pdf_path:
        result_area.insert(tk.END, "❌ No file selected.\n")
        return

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        result_area.insert(tk.END, "❌ The PDF seems empty or not text-based.\n")
        return

    result_area.delete("1.0", tk.END)
    result_area.insert(tk.END, "✅ PDF loaded successfully!\n\n")

    # ---------- Step 1: Keyword extraction ----------
    r = Rake(stopwords=stopwords.words("english"))
    r.extract_keywords_from_text(text)
    keywords = r.get_ranked_phrases()[:10]
    result_area.insert(tk.END, f"🔑 Keywords:\n{keywords}\n\n")

    # ---------- Step 2: Summarization ----------
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    summary = summarizer(text, max_length=120, min_length=30, do_sample=False)[0]["summary_text"]
    result_area.insert(tk.END, f"📝 Summary:\n{summary}\n\n")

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

# ---------- GUI ----------
root = tk.Tk()
root.title("📘 Text Mining App (PDF to Flashcards & MCQs)")
root.geometry("800x600")

open_button = tk.Button(root, text="📂 Select PDF & Process", command=process_pdf, bg="lightblue")
open_button.pack(pady=10)

result_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=90, height=30)
result_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

root.mainloop()
