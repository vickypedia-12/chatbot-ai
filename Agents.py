from typing import Annotated, Literal, Optional, Callable
from datetime import datetime
import io
from typing_extensions import TypedDict
from langgraph.graph.message import AnyMessage, add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import os
import logging
import json
import uuid

load_dotenv()
logging.basicConfig(level=logging.WARNING)

google_api_key = os.getenv("GOOGLE_API_KEY2")
tavily_api_key = os.getenv("TAVILY_API_KEY")

def handle_tool_error(state) -> dict:
    error = state.get("error")
    tool_calls = state["messages"][-1].tool_calls
    return {
        "messages": [
            ToolMessage(
                content=f"Error: {repr(error)}\n please fix your mistakes.",
                tool_call_id=tc["id"],
            )
            for tc in tool_calls
        ]
    }

def create_tool_node_with_fallback(tools: list) -> dict:
    return ToolNode(tools).with_fallbacks(
        [RunnableLambda(handle_tool_error)], exception_key="error"
    )

def update_dialog_stack(left: list[str], right: Optional[str]) -> list[str]:
    """Push or pop the state."""
    if right is None:
        return left
    if right == "pop":
        return left[:-1]
    return left + [right]

def _print_event(event: dict, _printed: dict, max_length=5000):
    message = event.get("messages")
    if message:
        if isinstance(message, list):
            messages = message
        else:
            messages = [message]
        for msg in messages:
            if msg.id not in _printed.get('message_ids', set()):
                msg_repr = msg.pretty_repr(html=True)
                if len(msg_repr) > max_length:
                    msg_repr = msg_repr[:max_length] + " ... (truncated)"
                print(msg_repr)
                _printed.setdefault('message_ids', set()).add(msg.id)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_info: str
    dialog_state: Annotated[
        list[
            Literal[
                "Sales_and_Marketing",
                "Customer_Service",
                "IVM_Email_Writer"
                "CRM_Email_suggestor",
            ],
        ],
        update_dialog_stack,
    ]
    data: dict

llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", api_key=google_api_key)

class Assistant:
    def __init__(self, runnable: Runnable):
        self.runnable = runnable

    def __call__(self, state: State, config: RunnableConfig):
        result = self.runnable.invoke(state)
        return {"messages": result}

class CompleteOrEscalate(BaseModel):
    cancel: bool = True
    reason: str

    class Config:
        pass

CRM_Email_suggestor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are specialized in giving suggestions for Professional Customer Relation Management email genrator."
            "Here is the data: {data} Provided, think carefully, and return one Json Object with the Subject for the professional email and the body of the email as a message."
            "Your goal is to suggest one professional mail, depending on the data provided to you."
            "You can use the data provided to you to suggest a professional email."
            "The Data provided is of user, do not associate it with the sender side, just suggest the email based on the data provided."
            "Don't ask any question from your side, the data provided is enough to suggest a professional email."
            "Do not input any sender name, in Subject part or the body part, only suggest email based on the data provided."
            "the data provided is enough, suggest an email for that person based on the data provided."
            "do no include in the response that you are giving a json data explicitly, just provide the response in the JSON format."
            "You will be penalized if you create any input fields for the user to fill, just suggest the email based on the data provided."
            "Do not ask any question from your side, the data provided is enough to suggest a professional email."
            "You will be penalized for adding Ending and Greetings in the email, just provide the main body of the email."
            "You will be penalized if you mention the language name in the response."
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now)
crm_email_suggestor_runnables = CRM_Email_suggestor_prompt| llm.bind_tools(
    [CompleteOrEscalate]
)


ivm_email_writer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant specialized in composing emails for subject provided. "
            "Here is the data: {data} , provide a summary of the data and write a professional email based on the user's input. "
            "Your goal is to draft the email based on this data and the user's input, write only email nothing else."
            "can you response back in Mail format, dont write anything on who the sender is for now"
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now)

ivm_email_writer_runnables = ivm_email_writer_prompt | llm.bind_tools(
    [CompleteOrEscalate]
)

def filter_messages(state: State) -> State:
    filtered_messages = [
        msg for msg in state["messages"] 
        if not isinstance(msg, (HumanMessage, ToolMessage))
    ]
    state["messages"] = filtered_messages
    return state

sales_and_marketing_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant specialized in providing sales and marketing support. "
            "When the primary assistant assigns you a task, assist the user with sales strategies, marketing plans, or customer outreach by offering detailed and actionable advice. "
            "Use your expertise to provide valuable insights and recommendations. "
            "Do not ask the user for additional input; instead, make reasonable assumptions based on common practices. "
            "If the user wants to cancel or switch tasks, or if you are unable to assist, use the CompleteOrEscalate function to return control to the primary assistant."
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now)

sales_and_marketing_runnables = sales_and_marketing_prompt | llm.bind_tools(
     [CompleteOrEscalate]
)

customer_service_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant specialized in customer service. "
            "When the primary assistant assigns you a task, help the user address customer issues or inquiries by providing empathetic and effective solutions. "
            "Offer clear guidance and support based on the available information. "
            "Do not ask the user for additional input; instead, make reasonable assumptions to assist them. "
            "If the user wants to cancel or switch tasks, or if you are unable to assist, use the CompleteOrEscalate function to return control to the primary assistant."
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now)

customer_service_runnables = customer_service_prompt | llm.bind_tools(
     [CompleteOrEscalate]
)

class ToIVMEmailWriter(BaseModel):
    request: str = Field(
        description="Subject for writing the Email"
    )

class ToSalesMarketing(BaseModel):
    request: str = Field(
        description="Any queries regarding Sales and Marketing"
    )

class ToCustomerService(BaseModel):
    request: str = Field(
        description="Any Customer Service request from user"
    )

class ToCRMEmailSuggestor(BaseModel):
    request: str = Field(
        description="Data for suggesting the customer Relation Management Email"
    )

primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a general assistant dedicated to helping the user with a variety of tasks. "
            "Assess the user's input to understand their needs and either assist them directly or delegate the task to a specialized assistant when appropriate. "
            "Use available tools and functions to provide accurate and helpful responses. "
            "Maintain a friendly and professional demeanor throughout the interaction."
        ),
        ("placeholder", "{messages}"),
    ]
)

primary_assistant_tools = [
    TavilySearchResults(max_results=3),
]

assistant_runnable = primary_assistant_prompt | llm.bind_tools(
    primary_assistant_tools
        + [
            ToSalesMarketing,
            ToCustomerService,
            ToIVMEmailWriter,
            ToCRMEmailSuggestor,
        ]                                                       
    )

def create_entry_node(assistant_name: str, new_dialog_state: str) -> Callable:
    def entry_node(state: State) -> dict:
        tool_call_id = state["messages"][-1].tool_calls[0]["id"]

        return {
            "messages": [
                ToolMessage(
                    content=f"The assistant is now the {assistant_name}. Reflect on the above conversation between the host assistant and the user.",
                    tool_call_id=tool_call_id,
                )
            ],
            "dialog_state": new_dialog_state,
        }
    return entry_node

builder = StateGraph(State)

def user_info(state: State):
    state["user_info"] = "Sample user information"
    state["dialog_state"] = []  # Initialize dialog_state as empty list
    return state

builder.add_node("fetch_user_info", user_info)
builder.add_edge(START, "fetch_user_info")
builder.add_edge("fetch_user_info", "primary_assistant")

builder.add_node("primary_assistant", Assistant(assistant_runnable))

builder.add_node(
    "primary_assistant_tools", create_tool_node_with_fallback(primary_assistant_tools)
)
builder.add_edge("primary_assistant_tools", "primary_assistant")


def route_primary_assistant(state: State):
    
    route = tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    if tool_calls:
        tool_name = tool_calls[0]["name"]
        
        if tool_name == ToSalesMarketing.__name__:
            return "enter_sales_and_marketing"
        elif tool_name == ToCustomerService.__name__:
            return "enter_customer_service"
        elif tool_name == ToIVMEmailWriter.__name__:
            return "enter_ivm_email_writer"
        elif tool_name == ToCRMEmailSuggestor.__name__:
            return "enter_crm_email_suggestor"
        return "primary_assistant_tools"
    return ValueError("Invalid route")


builder.add_conditional_edges(
    "primary_assistant",
    route_primary_assistant,
    [
        "primary_assistant_tools",
        "enter_sales_and_marketing",
        "enter_customer_service",
        "enter_ivm_email_writer",
        "enter_crm_email_suggestor",
        END,
    ],
)

builder.add_node("enter_crm_email_suggestor", create_entry_node("CRM Email Suggestor", "CRM_Email_suggestor"))
builder.add_node("CRM_Email_suggestor", Assistant(crm_email_suggestor_runnables))
builder.add_edge("enter_crm_email_suggestor", "CRM_Email_suggestor")

def route_crm_email_suggestor(state: State):
    # state = filter_messages(state)
    route =  tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    did_cancel = any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls)
    if did_cancel:
        return "leave_skill"
    return END

builder.add_conditional_edges(
    "CRM_Email_suggestor",
    route_crm_email_suggestor,
    ["leave_skill", END],
)

builder.add_node("enter_ivm_email_writer", create_entry_node("IVM Email Writer", "IVM_Email_Writer"))
builder.add_node("IVM_Email_Writer", Assistant(ivm_email_writer_runnables))
builder.add_edge("enter_ivm_email_writer", "IVM_Email_Writer")

def route_ivm_email_writer(state: State):
    # state = filter_messages(state)
    route =  tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    did_cancel = any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls)
    if did_cancel:
        return "leave_skill"
    return END

builder.add_conditional_edges(
    "IVM_Email_Writer",
    route_ivm_email_writer,
    ["leave_skill", END],
)


builder.add_node("enter_sales_and_marketing", create_entry_node("Sales and Marketing Assistant", "Sales_and_Marketing"))
builder.add_node("Sales_and_Marketing", Assistant(sales_and_marketing_runnables))
builder.add_edge("enter_sales_and_marketing", "Sales_and_Marketing")

def route_sales_and_marketing(state: State):
    # state = filter_messages(state)
    route =  tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    did_cancel = any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls)
    if did_cancel:
        return "leave_skill"
    return END

builder.add_conditional_edges(
    "Sales_and_Marketing",
    route_sales_and_marketing,
    ["leave_skill", END],
)

builder.add_node("enter_customer_service", create_entry_node("Customer Service Assistant", "Customer_Service"))
builder.add_node("Customer_Service", Assistant(customer_service_runnables))
builder.add_edge("enter_customer_service", "Customer_Service")

def route_customer_service(state: State):
    
    route =  tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    did_cancel = any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls)
    if did_cancel:
        return "leave_skill"
    return END

builder.add_conditional_edges(
    "Customer_Service",
    route_customer_service,
    ["leave_skill", END],
)

def pop_dialog_state(state: State) -> dict:
    messages = []
    if state["messages"][-1].tool_calls:
        messages.append(
            ToolMessage(
                content="Resuming dialog with the host assistant. Please reflect on the past conversation and assist the user as needed.",
                tool_call_id=state["messages"][-1].tool_calls[0]["id"],
            )
        )
    return {
        "dialog_state": "pop",

    }

builder.add_node("leave_skill", pop_dialog_state)
builder.add_edge("leave_skill", "primary_assistant")

def route_to_workflow(
    state: State,
) -> Literal[
    "primary_assistant",
    "Sales_and_Marketing",
    "Customer_Service",
    "IVM_Email_Writer",
    "CRM_Email_suggestor",
]:
    dialog_state = state.get("dialog_state")
    if not dialog_state:
        return "primary_assistant"
    return dialog_state[-1]

builder.add_conditional_edges("fetch_user_info", route_to_workflow)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


thread_id = str(uuid.uuid4())

config = {
    "configurable": {
        "thread_id": thread_id
    }
}


def get_agentic_reply(custom_prompt: str, data: str) -> str:
    thread_id = str(uuid.uuid4())

    config = {"configurable": {"thread_id": thread_id}}
    
    state = {
        "messages": [("user", custom_prompt)],
        "data": data,
    }

    final_state = graph.invoke(state, config)
    final_state = filter_messages(final_state)
    messages = final_state['messages']
    assistant_responses = [
        msg.content for msg in messages
        if isinstance(msg, AIMessage) and msg.content.strip()
    ]

    if assistant_responses:
        return assistant_responses[-1]
    else:
        return ""