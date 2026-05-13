import util

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, YouTubeTranscriptApiException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

llm_model = ChatOllama(
    model="qwen2.5:7b-instruct-q4_K_M",
    temperature=0,
)

vector_store = None
retriever = None
prompt = PromptTemplate(
    template="""
        You  are helpful assistant.
        Answer ONLY from the provided transcript context.
        if the context is insufficient, just say you don't know.

        {context}
        Question : {question}
    """
)

def format_docs(restrieved_docs):
    return "\n\n".join(doc.page_content for doc in restrieved_docs)



parser = StrOutputParser()



def get_transcript(url):
    video_id = util.get_video_id(url)
    transcriptApi = YouTubeTranscriptApi()

    try:
        transcript_list = transcriptApi.fetch(video_id=video_id, languages=["en"])
        return True, " ".join(chunk.text for chunk in transcript_list)

    except YouTubeTranscriptApiException as e:
        return False, str(e)
    
def create_vector_store(transcript_data):
    global vector_store, retriever

    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    chunks = splitter.create_documents([transcript_data])

    vector_store = FAISS.from_documents(chunks,embedding_model)
    print("=========Vector store=========")
    print(vector_store.index_to_docstore_id)

    retriever = vector_store.as_retriever(
        search_type = "similarity", 
        search_kwargs = {"k" : 2}
        )

def build_chain():

    parallel_chain = RunnableParallel({
    "context" : retriever | RunnableLambda(format_docs),
    "question" : RunnablePassthrough()
    })
    
    main_chain = parallel_chain | prompt | llm_model | parser 

    return main_chain


def get_answer(question):
    
    chain = build_chain()
    result = chain.invoke(question)
    return result

#================================================
def submit_url(url):
    success, data = get_transcript(url)
    if success:
        # print(data)
        create_vector_store(data)
        return True, "successful"
    else:
        return False, data
    

    
