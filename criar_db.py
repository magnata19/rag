from utils import (carregar_documentos, dividir_chunks,vetorizar_chunks)

def criar_db():
    documentos = carregar_documentos()
    chunks = dividir_chunks(documentos)
    vetorizar_chunks(chunks)

criar_db()