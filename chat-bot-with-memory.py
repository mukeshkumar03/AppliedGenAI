from langchain_ollama.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory
import gradio as gr
import uuid

# Setup ollama cloud model
llm = ChatOllama(model="gpt-oss:20b-cloud")

# Create a simple chat prompt
prompt = ChatPromptTemplate(
    messages=[
    ("system", "You are a friendly and helpful assistant named Zenbot"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Initialize chat history
store = {}
def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain = RunnableWithMessageHistory(
    runnable=prompt | llm,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

#response = chain.invoke({"input": "What is the capital of Mumbai?"})
#print(response.content)

# Function to handle user input and generate a response
def chatbot(user_input, history_state, session_id=str(uuid.uuid4())):
    response = chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    ).content

    if history_state is None:
        history_state = []
    history_state.append((user_input, response))

    return history_state, history_state, session_id


#def chatbot(input):
#    response = chain.invoke({"input": input})
#    return response.content

# Set up the Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## AI Chatbot")
    input_box = gr.Textbox(label="Ask a question", placeholder="Type your question here...")
    output_box = gr.Textbox(label="Response", interactive=False)
    submit_button = gr.Button("Submit")
    history_state = gr.State(value=None)
    session_id = gr.State(value=str(uuid.uuid4()))

    submit_button.click(
        fn=chatbot,
        inputs=[input_box, history_state, session_id],
        outputs=[output_box, history_state, session_id]
    )

# Launch the Gradio app
demo.launch()