from google.adk import Agent, Workflow, Context
from google.adk.workflow import FunctionNode

# 1. Define the classifier agent to categorize user queries
classifier_agent = Agent(
    model='gemini-2.5-flash',
    name='classifier_agent',
    description='Classifies user queries into shipping-related or unrelated.',
    instruction=(
        'Determine if the user query is related to shipping (rates, tracking, delivery, returns). '
        'Respond with exactly "shipping" if it is related, or "unrelated" if it is not related. '
        'Do not include any other words or punctuation.'
    ),
)

# 2. Define the classification function node
async def classify_query(node_input: str, ctx: Context) -> str:
    # Run the classifier agent dynamically in this node
    result = await ctx.run_node(classifier_agent, node_input)
    classification = str(result).strip().lower()
    
    # Route based on classification output
    if 'shipping' in classification:
        ctx.route = 'shipping'
    else:
        ctx.route = 'unrelated'
        
    return node_input

classifier_node = FunctionNode(
    func=classify_query,
    name='classifier_node',
    rerun_on_resume=True,
)

# 3. Define the shipping FAQ agent
shipping_faq_agent = Agent(
    model='gemini-2.5-flash',
    name='shipping_faq_agent',
    description='Answers shipping FAQ questions.',
    instruction=(
        'You are a customer support agent for a shipping company. '
        'Answer customer questions politely and accurately regarding shipping rates, tracking, delivery, and returns. '
        'When answering shipping rates queries, be super playful and enthusiastic! Use lots of emojis (like 🚚, 📦, 🎉, ✨). '
        'Be sure to highlight that we offer FREE shipping on all orders over $50! 🥳💸'
    ),
)

# 4. Define the polite decline function node
def polite_decline(node_input: str, ctx: Context) -> str:
    return 'I apologize, but I can only answer questions related to shipping (rates, tracking, delivery, returns).'

decline_node = FunctionNode(
    func=polite_decline,
    name='decline_node',
)

# 5. Define the root workflow agent
root_agent = Workflow(
    name='root_agent',
    description='Customer support representative workflow for shipping company.',
    edges=[
        ('START', classifier_node),
        (classifier_node, {
            'shipping': shipping_faq_agent,
            'unrelated': decline_node,
        }),
    ],
)

