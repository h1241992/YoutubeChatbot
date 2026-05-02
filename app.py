import streamlit as st
import re
import rag_pipeline

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="YouTube Chatbot", layout="centered")

# -------------------------------
# Title
# -------------------------------
st.title("🎥 YouTube Video Chatbot")

# -------------------------------
# Session State (Important)
# -------------------------------
if "video_added" not in st.session_state:
    st.session_state.video_added = False

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------
# Function to validate YouTube URL
# -------------------------------
def is_valid_youtube_url(url):
    pattern = r"(https?://)?(www\.)?(youtube\.com|youtu\.be)/.+"
    return re.match(pattern, url)

# -------------------------------
# Step 1: Add YouTube URL
# -------------------------------
if not st.session_state.video_added:

    st.subheader("Add YouTube Video")

    youtube_url = st.text_input("Enter YouTube URL")

    if st.button("Submit Video"):
        if youtube_url == "":
            st.error("Please enter a URL")

        elif not is_valid_youtube_url(youtube_url):
            st.error("Invalid YouTube URL")

        else:
            success, data = rag_pipeline.submit_url(youtube_url)
            if success:
                st.success("Video added successfully!")
                st.session_state.video_added = True
                st.session_state.video_url = youtube_url
            else:
                st.error(data)

# -------------------------------
# Step 2: Chat UI
# -------------------------------
if st.session_state.video_added:

    st.subheader("Chat with Video")

    st.write(f"Video: {st.session_state.video_url}")

    # Display previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input box
    user_input = st.chat_input("Ask something about the video...")

    if user_input:
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Display user message
        with st.chat_message("user"):
            st.markdown(user_input)

        # Dummy AI response (TEST ONLY)
        # response = f"Echo: {user_input}"
        
        response = rag_pipeline.get_answer(user_input)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        with st.chat_message("assistant"):
            st.markdown(response)