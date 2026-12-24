from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

BASE_FOLDER = 'base'
load_dotenv()

def carregar_documentos():
    try:
        carregador = PyPDFDirectoryLoader(BASE_FOLDER, glob="*.pdf")
        documentos = carregador.load()
        return documentos
    except Exception as erro:
        print(f'Deu ruim ao carregar os documentos. Erro: {erro}')

def dividir_chunks(documentos):
    #chunk_size define a quantidade de caracteres no chunk a ser lido
    #chunk_overlap define a quantidade de caracteres sobrepostos entre 2 chunks, ou seja, a intersecção entre 2 chunks
    separa_documentos = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )

    chunks = separa_documentos.split_documents(documentos)
    return chunks

def vetorizar_chunks(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma.from_documents(chunks, embeddings, persist_directory='database')
    print(f'DB criado {db}')