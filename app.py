import streamlit as st
import anthropic
import os
from policyengine_us import Simulation
import networkx as nx
import matplotlib.pyplot as plt

# Set up the Anthropic client
client = anthropic.Anthropic(
    api_key=os.environ.get(
        "ANTHROPIC_API_KEY", st.secrets["ANTHROPIC_API_KEY"]
    )
)
CLAUDE_MODEL = "claude-sonnet-5-5"

# Maximum computation tree depth.
MAX_DEPTH = 5


def get_explanation(variable, value, computation_log):
    prompt = f"""You are an AI assistant explaining US policy calculations.
    The user has run a simulation for the variable '{variable}' and got a result of {value}.
    Here's the computation log:
    {computation_log}
    
    Please explain this result in simple terms. Your explanation should:
    1. Briefly describe what {variable} is.
    2. Explain the main factors that led to this result.
    3. Mention any key thresholds or rules that affected the calculation.
    4. If relevant, suggest how changes in input might affect this result.
    
    Keep your explanation concise but informative, suitable for a general audience. Do not start with phrases like "Certainly!" or "Here's an explanation. It will be rendered as markdown, so preface $ with \\."""

    try:
        # Thinking tokens count toward max_tokens, so leave headroom beyond
        # the explanation itself.
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        return f"Failed to get explanation: {str(e)}"

    if response.stop_reason == "refusal":
        return "Failed to get explanation: Claude declined this request."
    # The response can begin with a thinking block, so read text blocks by type.
    explanation = "".join(
        block.text for block in response.content if block.type == "text"
    )
    if not explanation:
        return (
            "Failed to get explanation: the response contained no text "
            f"(stop reason: {response.stop_reason})."
        )
    return explanation


# Streamlit UI
st.title("PolicyEngine Computation Tree Explainer")
st.write(
    "This app summarizes the computation tree for a PolicyEngine US variable with Claude Sonnet 5.5."
)
st.info(
    "When you press **Calculate and Explain**, this app sends the steps of the calculation "
    "to Anthropic, the company that makes Claude, to write the explanation. The steps can "
    "show the age, income, state, marital status and number of children you enter. "
    "Made-up answers work just as well."
)

# Input fields
age = st.number_input("Your age", min_value=0, max_value=120, value=40)
income = st.number_input("Your employment income", min_value=0, value=20000)
married = st.checkbox("Are you married?")
DEFAULT_CHILD_AGE = 5
num_children = st.number_input(
    "Number of children (assumed age 5)", min_value=0, max_value=10, value=2
)
# Define US states only
US_STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC"
]

# Updated state selection
state = st.selectbox("State", options=US_STATES)

variable = st.text_input(
    "Variable to analyze (e.g., snap, eitc)", value="snap"
)
period = st.text_input("Period (e.g., 2024, 2024-01)", value="2024")

if st.button("Calculate and Explain"):
    # Create the situation dictionary
    situation = {
        "people": {
            "you": {
                "age": {period: age},
                "employment_income": {period: income},
            }
        },
        "families": {"your family": {"members": ["you"]}},
        "marital_units": {"your marital unit": {"members": ["you"]}},
        "tax_units": {"your tax unit": {"members": ["you"]}},
        "households": {
            "your household": {
                "members": ["you"],
                "state_name": {period: state},
            }
        },
    }

    # Define unit names explicitly
    unit_names = {
        "families": "your family",
        "marital_units": "your marital unit",
        "tax_units": "your tax unit",
        "households": "your household",
    }

    # Add spouse if married
    if married:
        situation["people"]["spouse"] = {
            "age": {period: age},
            "employment_income": {period: 0},
        }
        for unit, unit_name in unit_names.items():
            situation[unit][unit_name]["members"].append("spouse")

    # Add children
    for i in range(num_children):
        child_name = f"child_{i+1}"
        situation["people"][child_name] = {
            "age": {period: DEFAULT_CHILD_AGE},
            "employment_income": {period: 0},
        }
        for unit, unit_name in unit_names.items():
            if unit != "marital_units":  # Don't add children to marital units
                situation[unit][unit_name]["members"].append(child_name)

    # Run simulation
    simulation = Simulation(situation=situation)
    simulation.trace = True
    result = simulation.calculate(variable, period)
    # Explicitly define value
    value = result[0]

    # Get computation log
    log = simulation.tracer.computation_log
    log_lines = log.lines(aggregate=False, max_depth=4)
    log_str = "\n".join(log_lines)

    # Get explanation from Claude
    explanation = get_explanation(variable, value, log_str)

    # Display results
    st.write(f"{variable}: ${value:.2f}")

    st.subheader("Explanation")
    st.write(explanation)
    st.subheader("Computation Log")
    st.text(log_str)

# You might want to add a spinner or progress bar while waiting for the explanation
