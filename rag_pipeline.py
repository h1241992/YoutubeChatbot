import util

import os
os.environ['HF_HOME'] = 'F:/HuggingFace_Cache'
# os.environ["TRANSFORMERS_OFFLINE"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, YouTubeTranscriptApiException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate

local_embedding_model = HuggingFaceEmbeddings(model_name= 'sentence-transformers/all-MiniLM-L6-v2')

llm = HuggingFacePipeline.from_model_id(
    model_id="google/gemma-4-E2B-it",
    task="text-generation",
     pipeline_kwargs={
        "max_new_tokens": 1000,
        "temperature": 0.7,
        "top_p": 0.9,
        "do_sample": True,
        "return_full_text": False,
    }
)

local_model_gemma = ChatHuggingFace(llm = llm)
vector_store = None

def get_transcript(url):
    video_id = util.get_video_id(url)
    transcriptApi = YouTubeTranscriptApi()

    try:
        transcript_list = transcriptApi.fetch(video_id=video_id, languages=["en"])
        return True, " ".join(chunk.text for chunk in transcript_list)

    except YouTubeTranscriptApiException as e:
        return False, str(e)
    
def create_vector_store(transcript_data):
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    chunks = splitter.create_documents([transcript_data])
    vector_store = FAISS.from_documents(chunks,local_embedding_model)
    print("=========Vector store=========")
    print(vector_store.index_to_docstore_id)

#================================================
def submit_url(url):
    success, data = get_transcript(url)
    if success:
        # print(data)
        create_vector_store(data)
        return True, "successful"
    else:
        return False, data
    

    
