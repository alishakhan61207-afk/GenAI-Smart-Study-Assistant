import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="GenAI Smart Study Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 GenAI Smart Study Assistant")
st.caption("Your AI-Powered Learning Companion")
st.write("Choose a feature, enter your input, and generate an AI response.")

# Models are loaded only when their feature is used.
@st.cache_resource(show_spinner=False)
def load_text_generator():
    return pipeline("text2text-generation", model="google/flan-t5-base")

@st.cache_resource(show_spinner=False)
def load_summarizer():
    return pipeline("summarization", model="sshleifer/distilbart-cnn-6-6")

@st.cache_resource(show_spinner=False)
def load_qa_model():
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

@st.cache_resource(show_spinner=False)
def load_translator():
    return pipeline("translation_en_to_hi", model="Helsinki-NLP/opus-mt-en-hi")

feature = st.selectbox(
    "Select an AI Feature",
    [
        "AI Text Generator",
        "Text Summarizer",
        "Question Answering",
        "Sentiment Analysis",
        "Language Translator"
    ]
)

st.divider()

if feature == "AI Text Generator":
    st.subheader("✍️ AI Text Generator")
    prompt = st.text_area(
        "Enter your prompt:",
        height=130,
        placeholder="Example: Write a short paragraph about artificial intelligence."
    )

    if st.button("Generate Text", type="primary", use_container_width=True):
        if not prompt.strip():
            st.warning("Please enter a prompt.")
        else:
            try:
                with st.spinner("Loading the AI model and generating text..."):
                    model = load_text_generator()
                    result = model(
                        prompt.strip(),
                        max_new_tokens=150,
                        min_length=60,
                        do_sample=False,
                        num_beams=4,
                        repetition_penalty=1.3,
                        no_repeat_ngram_size=3
                    )

                st.success("Text generated successfully!")
                st.write(result[0]["generated_text"])

            except Exception as e:
                st.error(f"An error occurred: {e}")
elif feature == "Text Summarizer":
    st.subheader("📝 AI Text Summarizer")
    paragraph = st.text_area("Enter your paragraph:", height=190,
                             placeholder="Paste the paragraph you want to summarize.")
    if st.button("Generate Summary", type="primary", use_container_width=True):
        if not paragraph.strip():
            st.warning("Please enter a paragraph.")
        else:
            try:
                with st.spinner("Loading the AI model and generating summary..."):
                    model = load_summarizer()
                    result = model(paragraph.strip(), max_length=80, min_length=25, do_sample=False)
                st.success("Summarization completed successfully!")
                st.write(result[0]["summary_text"])
            except Exception as e:
                st.error(f"An error occurred: {e}")

elif feature == "Question Answering":
    st.subheader("❓ AI Question Answering System")
    context = st.text_area("Enter your paragraph/context:", height=160)
    question = st.text_input("Enter your question:")
    if st.button("Get Answer", type="primary", use_container_width=True):
        if not context.strip() or not question.strip():
            st.warning("Please enter both context and question.")
        else:
            try:
                with st.spinner("Loading the AI model and finding the answer..."):
                    model = load_qa_model()
                    result = model(question=question.strip(), context=context.strip())
                st.success("Answer generated successfully!")
                st.write("**AI Answer:**", result["answer"])
                st.write("**Confidence Score:**", round(result["score"], 3))
            except Exception as e:
                st.error(f"An error occurred: {e}")

elif feature == "Sentiment Analysis":
    st.subheader("😊 AI Sentiment Analysis")
    sentence = st.text_input("Enter a sentence to analyze:",
                             placeholder="Example: I really enjoyed this learning experience.")
    if st.button("Analyze Sentiment", type="primary", use_container_width=True):
        if not sentence.strip():
            st.warning("Please enter a sentence.")
        else:
            try:
                with st.spinner("Loading the AI model and analyzing..."):
                    model = load_sentiment_model()
                    result = model(sentence.strip())[0]
                st.success("Analysis completed successfully!")
                st.write("**Sentiment:**", result["label"])
                st.write("**Confidence Score:**", round(result["score"], 3))
            except Exception as e:
                st.error(f"An error occurred: {e}")

elif feature == "Language Translator":
    st.subheader("🌐 AI Language Translator")
    english_text = st.text_area("Enter English text below:", height=150,
                                placeholder="Type the English text you want to translate into Hindi.")
    if st.button("Translate to Hindi", type="primary", use_container_width=True):
        if not english_text.strip():
            st.warning("Please enter English text.")
        else:
            try:
                with st.spinner("Loading the AI model and translating..."):
                    model = load_translator()
                    result = model(english_text.strip())
                st.success("Translation completed successfully!")
                st.write("**Hindi Translation:**")
                st.write(result[0]["translation_text"])
            except Exception as e:
                st.error(f"An error occurred: {e}")

st.divider()
st.caption("Developed using Python, Streamlit, and pre-trained Hugging Face models.")
