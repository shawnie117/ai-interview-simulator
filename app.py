import gradio as gr
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def start_interview(role, company):
    model = genai.GenerativeModel('gemini-1.5-pro')
    chat = model.start_chat(history=[])
    
    initial_prompt = f"I am a candidate for the {role} position at {company}. Please start the interview by introducing yourself as the interviewer and asking me the first question."
    
    response = chat.send_message(initial_prompt)
    return response.text, [] # Return text and empty history for chat component

def respond(message, chat_history, role, company):
    model = genai.GenerativeModel('gemini-1.5-pro')
    # Reconstruct history for the chat
    formatted_history = []
    for human, ai in chat_history:
        formatted_history.append({"role": "user", "parts": [human]})
        formatted_history.append({"role": "model", "parts": [ai]})
    
    chat = model.start_chat(history=formatted_history)
    response = chat.send_message(message)
    
    chat_history.append((message, response.text))
    return "", chat_history

def get_feedback(chat_history):
    if not chat_history:
        return "No interview data to analyze."
    
    model = genai.GenerativeModel('gemini-1.5-pro')
    interview_text = ""
    for human, ai in chat_history:
        interview_text += f"Interviewer: {ai}\nCandidate: {human}\n"
    
    prompt = f"""
    Analyze the following mock interview and provide detailed feedback for the candidate:
    
    {interview_text}
    
    Feedback Format:
    1. **Overall Performance Score:** (Out of 10)
    2. **Strengths:** (What did the candidate do well?)
    3. **Areas for Improvement:** (Specific answers that could be better)
    4. **Better Answer Suggestions:** (Provide an example of a great answer for one of the questions asked)
    5. **Final Tips:** (General advice for the real interview)
    """
    
    response = model.generate_content(prompt)
    return response.text

# Custom CSS
custom_css = """
footer {visibility: hidden}
.gradio-container {
    background-color: #f3f4f6;
}
#header {
    text-align: center;
    margin-bottom: 2rem;
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="blue")) as demo:
    with gr.Column(elem_id="header"):
        gr.Markdown("# 🤖 AI Interview Simulator")
        gr.Markdown("Practice your interview skills with an intelligent AI interviewer.")
    
    with gr.Row():
        with gr.Column(scale=1):
            role_input = gr.Textbox(label="Job Role", placeholder="e.g., Software Engineer", value="Software Engineer")
            company_input = gr.Textbox(label="Company Name", placeholder="e.g., Google", value="Tech Corp")
            start_btn = gr.Button("Start Interview", variant="primary")
            gr.Markdown("---")
            feedback_btn = gr.Button("Get Interview Feedback", variant="secondary")
            feedback_output = gr.Markdown(label="Analysis & Feedback")
        
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Interview Chat", height=500)
            msg = gr.Textbox(label="Your Answer", placeholder="Type your response here...", lines=2)
            clear = gr.Button("Clear Chat")

    # State for keeping track of the role/company
    start_btn.click(fn=start_interview, inputs=[role_input, company_input], outputs=[msg, chatbot])
    
    msg.submit(respond, [msg, chatbot, role_input, company_input], [msg, chatbot])
    feedback_btn.click(get_feedback, inputs=[chatbot], outputs=[feedback_output])
    clear.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch()
