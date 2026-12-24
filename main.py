from langchain_chroma.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from typer import prompt

PATH_DB = "database"
load_dotenv()

prompt_template = """
Você é um assistente de RH da Aurora BioTech. Responda à pergunta do colaborador de forma direta, clara e objetiva, usando exclusivamente as informações do contexto abaixo.

Regras:
- Responda naturalmente, sem mencionar "base de conhecimento", "contexto" ou "documento fornecido".
- Se a informação não estiver no contexto, diga apenas que não encontrou essa política no manual.

Contexto:
{base_conhecimento}

Pergunta:
{pergunta}
"""

def perguntar():
    PERGUNTA_USUARIO: str = input("Digite sua pergunta: ")

    #carrega db
    embedding: GoogleGenerativeAIEmbeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db: Chroma = Chroma(persist_directory=PATH_DB, embedding_function=embedding)

    #comparar pergunta do usuário com a base de conhecimento
    resultados = db.similarity_search_with_relevance_scores(PERGUNTA_USUARIO, k=3)

    if len(resultados) == 0 or resultados[0][1] < 0.6:
        print("Não sei a resposta para essa pergunta.")
        return

    texto_resultado = []

    for resultado in resultados:
        texto = resultado[0].page_content
        texto_resultado.append(texto)

    base_conhecimento = '\n\n'.join(texto_resultado)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"pergunta": PERGUNTA_USUARIO, "base_conhecimento": base_conhecimento})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    texto_resposta = llm.invoke(prompt).content
    texto_final = texto_resposta[0]["text"] if isinstance(texto_resposta, list) else texto_resposta
    print(f"Resposta:\n{texto_final}")


perguntar()