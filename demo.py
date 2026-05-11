import os

import bs4

)


# 1、加载数据: 一篇博客内容数据
loader = WebBaseLoader(
    web_paths=['https://lilianweng.github.io/posts/2023-06-23-agent/'],
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(class_=('post-header', 'post-title', 'post-content'))
    )
)

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

splits = splitter.split_documents(docs)

# 2、存储
vectorstore = Chroma.from_documents(splits, embedding = DashScopeEmbeddings())

# 3、检索器
retriever = vectorstore.as_retriever()

# 整合

# 创建一个问题的模板
system_prompt = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer 
the question. If you don't know the answer, say that you 
don't know. Use three sentences maximum and keep the answer concise.\n

{context}
"""
prompt = ChatPromptTemplate.from_messages(  # 提问和回答的 历史记录  模板
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

chat_history = [
    HumanMessage(content = '你好我叫jack'),
    AIMessage(content = '好的我之后称呼你为black jack')
]

# 得到chain
chain1 = create_stuff_documents_chain(llm, prompt)

chain2 = create_retrieval_chain(retriever, chain1)

resp = chain2.invoke({'input': "What is my name? What is Task Decomposition?",'chat_history': chat_history})

print(resp['answer'])