import streamlit as st
from transformers import BlenderbotTokenizer, BlenderbotForConditionalGeneration

# Load model once and cache it
@st.cache_resource
def load_model():
    model_name = "facebook/blenderbot-400M-distill"
    tokenizer = BlenderbotTokenizer.from_pretrained(model_name)
    model = BlenderbotForConditionalGeneration.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# Streamlit page setup
st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

# --- Custom CSS for chat bubbles ---
st.markdown("""
    <style>
        .chat-container {
            max-height: 480px;
            overflow-y: auto;
            padding: 10px;
            background-color: #f7f7f8;
            border-radius: 10px;
            margin-bottom: 10px;
        }
        .user-bubble {
            background-color: #DCF8C6;
            color: #000;
            padding: 10px;
            border-radius: 10px;
            margin: 5px;
            text-align: right;
        }
        .bot-bubble {
            background-color: #E6E6E6;
            color: #000;
            padding: 10px;
            border-radius: 10px;
            margin: 5px;
            text-align: left;
        }
        .title {
            text-align: center;
            font-size: 1.8em;
            font-weight: bold;
            color: #333;
        }
        .subtext {
            text-align: center;
            color: #666;
            margin-bottom: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown('<div class="title">🤖 Free AI Chatbot (Open Source LLM)</div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">Chat with your own AI assistant — no API keys, no costs, 100% free!</div>', unsafe_allow_html=True)

# --- Chat history ---
if "history" not in st.session_state:
    st.session_state.history = []

# --- Chat display area ---
st.markdown('<div class="chat-container">', unsafe_allow_html=True)
for sender, message in st.session_state.history:
    if sender == "You":
        st.markdown(f'<div class="user-bubble"><b>You:</b> {message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-bubble"><b>Bot:</b> {message}</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# --- User input ---
user_input = st.text_input("Type your message:", placeholder="Say something...")

if user_input:
    # Generate bot reply
    inputs = tokenizer([user_input], return_tensors="pt")
    reply_ids = model.generate(**inputs)
    bot_reply = tokenizer.decode(reply_ids[0], skip_special_tokens=True)

    # Save chat history
    st.session_state.history.append(("You", user_input))
    st.session_state.history.append(("Bot", bot_reply))

    # Clear the input field and rerun to refresh chat
    st.session_state.input = ""
    st.experimental_rerun()
