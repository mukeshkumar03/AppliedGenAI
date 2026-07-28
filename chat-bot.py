from langchain_ollama.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import gradio as gr

# Setup ollama cloud model
llm = ChatOllama(model="gpt-oss:20b-cloud")

# Create a simple chat prompt
prompt = ChatPromptTemplate(
    messages=[
    ("system", "You are a helpful assistant"),
    ("human", "{input}")
])

chain = prompt | llm

#response = chain.invoke({"input": "What is the capital of Mumbai?"})
#print(response.content)

# Function to handle user input and generate a response
def chatbot(input):
    response = chain.invoke({"input": input})
    return response.content

# Set up the Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## AI Chatbot")
    input_box = gr.Textbox(label="Ask a question", placeholder="Type your question here...")
    output_box = gr.Textbox(label="Response", interactive=False)
    submit_button = gr.Button("Submit")

    submit_button.click(
        fn=chatbot,
        inputs=input_box,
        outputs=output_box
    )

# Launch the Gradio app
demo.launch()