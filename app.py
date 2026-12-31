import streamlit as st
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Topic: an online shop. Change these to your own questions and answers.
FAQS = {
    "How can I track my order?": "Open My Orders and click Track.",
    "How do I cancel my order?": "Go to My Orders and click Cancel before it ships.",
    "What is the return policy?": "You can return items within 7 days of delivery.",
    "When will I get my refund?": "Refunds take 5 to 7 working days.",
    "What payment methods do you accept?": "We accept UPI, cards and cash on delivery.",
    "How long does delivery take?": "Delivery usually takes 3 to 5 days.",
    "How do I reset my password?": "Click Forgot Password on the login page.",
    "How can I contact customer support?": "Email support@example.com.",
}

stemmer = PorterStemmer()


def preprocess(text):
    words = wordpunct_tokenize(text.lower())
    return [stemmer.stem(w) for w in words if w.isalnum() and w not in ENGLISH_STOP_WORDS]


questions = list(FAQS)
vectorizer = TfidfVectorizer(analyzer=preprocess)
faq_vectors = vectorizer.fit_transform(questions)


def reply(text):
    scores = cosine_similarity(vectorizer.transform([text]), faq_vectors)[0]
    best = scores.argmax()
    if scores[best] < 0.3:
        examples = "\n".join(f"- {q}" for q in questions[:3])
        return f"Sorry, I'm not sure. Try asking:\n{examples}"
    return f"{FAQS[questions[best]]}\n\n*Match: {scores[best]:.0%}*"


st.title("🤖 FAQ Chatbot")
st.caption("Ask me about orders, returns, payments or delivery.")
history = st.session_state.setdefault("history", [])

if prompt := st.chat_input("Type your question"):
    history.append(("user", prompt))
    history.append(("assistant", reply(prompt)))

for role, message in history:
    st.chat_message(role).markdown(message)
