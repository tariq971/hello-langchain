
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
# Load environment variables
load_dotenv()

MAX_ITERATIONS=10
MODEL="qwen3:1.7b"

@tool
def get_product_price(product : str )-> float:
    """ Look up price of a product in the catelog."""
    print(f" >> Executing get_product_price(product='{product}')")
    prices = {
    "laptop": 1299.99,
    "headphone": 149.95,
    "smartphone": 899.99,
    "keyboard": 79.99,
    "mouse": 29.99,
    "monitor": 249.99,
    "tablet": 499.99,
    "smartwatch": 199.99,
    "printer": 159.99,
    "webcam": 69.99,
    "microphone": 119.99,
    "speaker": 89.99,
    "charger": 24.99,
    "power_bank": 39.99,
    "usb_drive": 14.99,
    "external_hard_drive": 89.99,
    "ssd": 109.99,
    "ram": 59.99,
    "graphics_card": 599.99,
    "processor": 349.99,
    "motherboard": 189.99,
    "computer_case": 79.99,
    "cooling_fan": 19.99,
    "router": 99.99,
    "modem": 69.99,
    "ethernet_cable": 9.99,
    "projector": 399.99,
    "television": 799.99,
    "camera": 699.99,
    "tripod": 49.99,
    "gaming_console": 499.99,
    "game_controller": 59.99,
    "gaming_chair": 199.99,
    "desk": 149.99,
    "office_chair": 179.99,
    "backpack": 49.99,
    "mouse_pad": 12.99,
    "smart_glasses": 299.99,
    "fitness_tracker": 79.99,
    "bluetooth_earbuds": 99.99,
    "soundbar": 159.99,
    "microwave": 129.99,
    "refrigerator": 899.99,
    "washing_machine": 599.99,
    "air_conditioner": 749.99,
    "electric_kettle": 34.99,
    "coffee_machine": 119.99,
    "vacuum_cleaner": 149.99,
    "electric_iron": 39.99,
    "hair_dryer": 29.99
}
    return prices.get(product,0)

@tool
def apply_discount(price:float, discount_tier :str)-> float:
    """ Apply a discount tier to a price and return the final price.
    Available tier: bronze, silver, gold."""
    print(f"   >> Executing apply_discount(price={price},discount_tier={discount_tier})")
    discount_percentages={"bronze":5,"silver":12, "gold":23}
    discount=discount_percentages.get(discount_tier,0)
    return round(price * (1-discount/100),2)   


@traceable (name="Langchain Agent Loop")
def run_agent(question:str):
    tools=[get_product_price, apply_discount]
    tools_dict={t.name:t for t in tools}
    
    llm=init_chat_model(f"ollama:{MODEL}",temperature=0)
    llm_with_tools=llm.bind_tools(tools)
    
    print(f"Question: {question}")
    print("=" * 60)
    
    messages=[
        
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
                "if product is mis spelled with used find it related product and make it correct then tell the price and respected discount"
            )
            
        ),
        HumanMessage(content=question)
    ]
    for iteration in range(1,MAX_ITERATIONS + 1):
        print(f"\n ----- iteration {iteration}")
        # ai_message=llm_with_tools.invoke(messages)
        ai_message = llm_with_tools.invoke(messages)

        # print("AI MESSAGE:", ai_message)
        # print("TOOL CALLS:", ai_message.tool_calls)
        
        tool_calls=ai_message.tool_calls
        # if no tool calls this is the final answer
        if not tool_calls:
            print(f"\n final Answer : {ai_message.content}")
            return ai_message.content
        
        tool_call=tool_calls[0]
        tool_name=tool_call.get("name")
        tool_args=tool_call.get("args",{})
        tool_call_id=tool_call.get("id")
        
        print(f"  [Tool Selected] {tool_name} with args:{tool_args}")
        
        tool_to_use=tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f" Tool {tool_name} is no found")
        
        observation = tool_to_use.invoke(tool_args)
        print(f" [tool Resut ] {observation}") 
        # messages.append(ai_message)
        # messages.append(
        #     ToolMessage(content=str(observation),tool_call_id=tool_call_id)
        # )
    print("Erro : Max iteration reached without a final answer")
    return None    
if __name__=="__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result=run_agent("waht is the price of a hair_ryer after applying a gold discount?")

