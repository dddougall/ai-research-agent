import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.utilities import SerpAPIWrapper
from langchain.tools import Tool, tool
import requests
from bs4 import BeautifulSoup

load_dotenv()

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 0.5rem;
}
    .sub-header {
        text_align: center;
        color: #666;
        margin-bottom: 2rem;
}
    .tool-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        border-radius: 20px;
        background-color: #e1f5ff;
        color: #0066cc;
        font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_tools():
    """Initialize tools"""

    search = SerpAPIWrapper()
    search_tool = Tool(
        name="web_search",
        description="Search the internet for current information, news, facts. Input: search query.",
        func=search.run
    )


    @tool
    def read_webpage(url: str) -> str:
        """Read full content from webpage. Input: URL"""
        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')
            for element in soup(['script', 'style', 'nav', 'footer', 'aside']):
                element.decompose()

            text = soup.get_text(separator='\n', strip=True)
            lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 30]
            clean_text = '\n'.join(lines)[:2000]

            return f"Content from {url}:\n{clean_text}"
        except Exception as e:
            return f"Error: {str(e)}"
    


    @tool
    def calculator(expression: str) -> str:
        """Calculate math. Input: expression like '347 * 29'"""
        try:
            result = eval(expression)
            return f"Result: {result}"
        except:
            return f"Error: {str(e)}"
    

    @tool
    def text_analyzer(text: str)-> str:
        """Analyze text statistics. Input: text string""" 
        chars = len(text)
        words = len(text.split())
        sentences = text.count('.') + text.count('!') + text.count('?')
        return f"📊 Characters: {chars} | Words: {words} | Sentences: {sentences}"   

    return [search_tool, read_webpage, calculator, text_analyzer] 


@st.cache_resource
def get_agent():
    """Initialize agent"""
    tools = get_tools()
    llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo-16k")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI research assistant with these tools:
         
🔍 web_search - Find current information
📝 read_webpage - Read full articles
🧮 calculator - Math calculations
📊 text_analyzer - Text statistics
         
Be concise, use tools needed, cite sources."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_functions_agent(llm, tools, prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=10,
        max_execution_time=60,
        handle_parsing_errors=True
    )


if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'agent' not in st.session_state:
    st.session_state.agent = get_agent()

st.markdown('<div class="main-header">🤖 AI Research Assistant </div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Powered by LangChain & OpenAI </div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("🛠️ Tools Available")
    st.markdown("""
    <div class="tool-badge">🔍 Web Search</div>
    <div class="tool-badge">📝 Article Reader</div>
    <div class="tool-badge">🧮 Calculator</div>
    <div class="tool-badge">📊Text Analyzer</div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.header("💡Try These")
    examples = [
        "Latest AI news",
        "Calculate 15% of 2847",
        "Bitcoin price",
        "Python tutorials"
    ]

    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state.example_query = ex

    st.markdown("---")

    st.metric("Messages", len(st.session_state.messages))

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Ask me anything..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            try:
                # Build chat history
                chat_history = []
                for msg in st.session_state.messages[-1:]:
                    if msg ["role"] == "user":
                        chat_history.append(("human", msg["content"]))
                    else:
                        chat_history.append(("ai", msg["content"]))

                # Get response
                response = st.session_state.agent.invoke({
                    "input": prompt,
                    "chat_history": chat_history
                })

                answer = response['output']
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})


if 'example_query' in st.session_state:
    example = st.session_state.example_query
    del st.session_state.example_query

    st.session_state.messages.append({"role": "user", "content": example})

    with st.spinner("🤔 Thinking..."):
        try:
            chat_history = []
            for msg in st.session_state.messages[-1:]:
                if msg ["role"] == "user":
                    chat_history.append(("human", msg["content"]))
                else:
                    chat_history.append(("ai", msg["content"]))

            response = st.session_state.agent.invoke({
                "input": example,
                "chat_history": chat_history
            })

            answer = response['output']
            st.session_state.messages.append({"role": "assistant", "content": answer})

        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            
    st.rerun()


if len(st.session_state.messages) == 0:
    st.info("👋 Hello! I'm your AI research assistant. Ask me anything!")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **I can:**
        - 🔍 Search the web
        - 📝 Read articles
        - 🧮 Calculate math
        """)

    with col2:
        st.markdown("""
        **Try asking:**
        - "Latest tech news"
        - "What's 25% of 847?"
        - "Summarize AI trends"
        """)
                  
                    
                    
