import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, FewShotChatMessagePromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_upstage import UpstageEmbeddings
from langchain_core.chat_history import InMemoryChatMessageHistory

from config import answer_examples

load_dotenv()
google_api_key = os.environ.get("GOOGLE_API_KEY")
pinecone_api_key = os.environ.get("PINECONE_API_KEY")

def get_retriever():
    embedding = UpstageEmbeddings(model="solar-embedding-1-large")
    index_name = 'tax-index'
    database = PineconeVectorStore.from_existing_index(embedding=embedding, index_name=index_name)
    retriever = database.as_retriever(search_kwargs={'k': 4})
    return retriever

def get_llm(model='gemini-2.5-flash'):
    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key=google_api_key,
    )
    return llm

def get_dictionary_chain():
    dictionary = ["사람을 나타내는 표현 -> 거주자"]

    prompt_dic = ChatPromptTemplate.from_template(f"""
            사용자의 질문을 보고, 우리의 사전을 참고해서 사용자의 질문을 변경해주세요.
            만약 변경할 필요가 없다고 판단된다면, 사용자의 질문을 변경하지 않아도 됩니다.
            그런 경우에는 질문만 리턴해주세요
            사전: {dictionary}

            질문: {{question}}
        """)
    llm = get_llm()
    dictionary_chain = prompt_dic | llm | StrOutputParser()
    return dictionary_chain

def get_qa_chain():
    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "{input}"),
            ("ai", "{answer}")
        ]
    )
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=answer_examples
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "당신은 소득세법 전문가입니다. 사용자의 소득세법에 관한 질문에 답변해주세요"
                "아래에 제공된 문서를 활용해서 답변해주시고"
                "답변을 알 수 없다면 모른다고 답변해주세요"
                "답변을 제공할 때는 소득세법 (XX조)에 따르면 이라고 시작하면서 답변해주시고"
                "\n\n"
                "{context}"
            ),
            few_shot_prompt,
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{question}")
        ]
    )
    retriever = get_retriever()
    llm = get_llm()
    qa_chain = (
            {
                "context": itemgetter("question") | retriever,
                "question": itemgetter("question"),
                "chat_history": itemgetter("chat_history"),
            }
            | prompt
            | llm
            | StrOutputParser()
    )
    return qa_chain

def get_ai_message(user_message, chat_history_list):
    dictionary_chain = get_dictionary_chain()
    qa_chain = get_qa_chain()

    chat_history = InMemoryChatMessageHistory()
    for message in chat_history_list:
        if message["role"] == "user":
            chat_history.add_user_message(message["content"])
        elif message["role"] == "ai":
            chat_history.add_ai_message(message["content"])

    conversational_rag_chain = RunnableWithMessageHistory(
        qa_chain,
        lambda session_id: chat_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    modified_question = dictionary_chain.invoke({"question": user_message})
    ai_message = conversational_rag_chain.invoke(
        {"question": modified_question},
        config={"configurable": {"session_id": "any_string"}}
    )
    return ai_message